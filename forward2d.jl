# =============================================================================
#  2D forward model pieces:
#  the heaters and frequencies, the SBP multiblock operator (interface and wall
#  conditions by SATs or by projection) and the solves of
#      (𝒜 + s W) u_l = W b_l,    F_jl(s) = b_jᵀ W u_l
#  on the unit box, with either u = 0 on the walls (Dirichlet, a heat sink) or
#  -k ∂u/∂n = h_c u (Robin, heat loss to the surrounding air).
# =============================================================================

include("sbp_operators.jl")           # sbp_block, sbp_varcoef_block

const k0 = 1.0                                    #The background conductivity
const heaters = [(x, 0.9) for x in (0.2, 0.4, 0.6, 0.8)]    # Heater locations (x, y)
const w_heater = 0.02                           # Width of the Gaussian heater blobs (interior heaters)
const a_heater = 0.1                            # Half-width of the surface heaters (≤ 0.1: disjoint supports)
const svals = im .* 10 .^ range(0, 3, length = 8)  # lock-in s = iω: 8 frequencies ω log-spaced in [1, 10³]
const κ = 2.0                                     # safety factor on the minimal penalties
const h_c = 1.0                                   # heat-transfer coefficient of Robin walls

# Heaters = sensors. Interior heaters (used by the discretization studies): a Gaussian
# blob of heat production b_l around (x_l, 0.9), with load W b_l. Surface heaters
# (with Robin walls): a heat flux q_l(x) into the top wall y = 1, entering through
# -k ∂u/∂n = h_c u - q_l, with load ∫ q_l v ds; the sensor reads the same
# q_l-weighted average of the surface temperature. Either way F_jl = L_jᵀ u_l with
# L the load vectors, so F stays symmetric.
# The surface flux is q_l = cos²(π t/2) for t = (x - x_l)/a_heater, |t| < 1, and 0
# otherwise (half its peak at ±a/2 = ±0.05, close to the old Gaussian of width 0.04).
#  - With a_heater ≤ 0.1 (half the spacing) the four supports are disjoint (at 0.1 they
#    touch at one node, where both are 0), so with W diagonal the loads are exactly
#    orthogonal, L_jᵀ W⁻¹ L_l = 0 for j ≠ l. The centres are multiples of the block size
#    0.05, so all four see the same nodes and have the same norm β: UᵀL = β E₁ (rom.jl).
#  - With a_heater = 0.1 the support ends lie on element boundaries, so q_l is smooth
#    inside every element and the FOM resolves it as well as a Gaussian (data error
#    1.4e-5 at h = 1/80, against 9.7e-4 for a C^∞ bump of half-width 0.08, whose
#    flat ends inside the elements are hard to resolve).

heater(x, y, (xl, yl)) = exp(-((x - xl)^2 + (y - yl)^2) / (2w_heater^2)) # Heater located inside the domain
surface_heater(x, xl) = (t = (x - xl) / a_heater; abs(t) < 1 - 1e-12 ? cos(π * t / 2)^2 : 0.0)   # on the top surface
interior_loads(x, y, W) = W * reduce(hcat, [heater.(x, y, Ref(hl)) for hl in heaters])  # Load vectors for interior heaters
function surface_loads(m)
    haskey(m.wall, :ymax) || error("surface heaters need Robin walls")
    return reduce(hcat, [m.wall[:ymax] .* surface_heater.(m.x, hl[1]) for hl in heaters])
end

# the test problem: three rectangular targets D_i with k = k0 (1 + c_i); the box is
# cut along every target edge into 5 × 5 blocks
const c_true = [4.0, -0.5, 2.0]                   # k = 5, 0.5 and 3 times k0
const xcuts = [0.0, 0.15, 0.4, 0.55, 0.85, 1.0]   # block edges, multiples of 0.05
const ycuts = [0.0, 0.2, 0.4, 0.55, 0.8, 1.0]
const target_blocks = [(2, 4), (4, 3), (2, 2)]    # (column, row) of D_1, D_2, D_3: depths 0.2–0.45, 0.45–0.6, 0.6–0.8
const targets = [(xcuts[i], xcuts[i + 1], ycuts[j], ycuts[j + 1]) for (i, j) in target_blocks]

"""
    targets_model(acc, r; method = :sat, basis = :fd, walls = :dirichlet)

The multiblock model of the test problem with r intervals (`:fd`, h = 0.05/r) or r
elements of degree acc (`:lgl`, h = 0.05/(acc r) on average) per 0.05: the grid
`x`, `y`, the norm `W` and the affine pieces of 𝒜(c) = 𝒜₀ + Σ c_i 𝒜_i, with 𝒜₀ the
operator for k = k0 everywhere (with the Robin wall term, which does not depend
on c, for `walls = :robin`) and 𝒜_i = k0 G_{D_i} the piece of target i; `op(c)`
assembles 𝒜(c). Also `h`, the block pieces `G`, `Z`, `blocks` and the wall
quadrature weights `wall` of multiblock.
"""
function targets_model(acc, r; method = :sat, basis = :fd, walls = :dirichlet)
    # Construct the multiblock operator
    units(cuts) = [round(Int, (cuts[i + 1] - cuts[i]) / 0.05) for i in 1:(length(cuts) - 1)]
    m = multiblock(acc, xcuts, ycuts, units(xcuts) .* r, units(ycuts) .* r; method, basis, walls)

    #Construct the operator A_0 and A_i
    A0 = k0 * sum(m.G) + m.R
    Ai = [k0 * m.G[i, j] for (i, j) in target_blocks]
    op(c) = A0 + sum(c[t] * Ai[t] for t in eachindex(Ai))

    return (; m.x, m.y, m.W, A0, Ai, op, h = basis == :fd ? 0.05 / r : 0.05 / (acc * r), G = vec(m.G),
            m.Z, m.blocks, m.wall)
end

"""
    multiblock(acc, xcuts, ycuts, nx, ny; method = :sat, basis = :fd, walls = :dirichlet)

SBP on the tensor-product blocks cut at `xcuts` × `ycuts`, neighbouring blocks
sharing their grid along the common side. The 1D operators come from `basis`:

  - `:fd`: the finite-difference operators of Mattsson & Nordström (2004) of
    order `acc`, with `nx[i]` × `ny[j]` intervals in block (i, j);
  - `:lgl`: spectral elements: block (i, j) is split into `nx[i]` × `ny[j]` equal
    elements, each with the Legendre–Gauss–Lobatto nodes of degree `acc` and the
    dense first-derivative matrix D₁, in the same SBP form (H the LGL weights,
    M = D₁ᵀ H D₁, d₀ and d_N its end rows; see lgl_block). With `:projection` this
    is the continuous spectral element method.

Each block (or element) contributes its volume term uᵀ V_b v,
V_b = H_y ⊗ M_x + M_y ⊗ H_x, and the boundary and interface conditions come from
`method`:

  - `:sat`: on each side the symmetric SATs of exploratory/sbp_vs_fv_1d.jl in the normal
    direction (Dirichlet at the walls, half of the interface terms at an
    interface). The unknowns are the block grid values, with the interface nodes
    duplicated.
  - `:projection`: the conditions that do not involve k, u = 0 at the walls and
    u continuous across the interfaces, are imposed by the W-orthogonal projection
    onto them, written as u = Z ũ: the copies of an interface node (up to four at
    a block corner) share one unknown and the wall nodes are removed (they stay
    for Robin walls). Then the
    pieces are Zᵀ V_b Z and the norm is ZᵀWZ (still diagonal); the flux continuity
    k_L ∂u_L = k_R ∂u_R holds naturally, as in conforming finite elements. This is
    the SAT scheme restricted to continuous grid functions, where its interface
    terms vanish.

With `walls = :robin` the walls lose heat to the air, -k ∂u/∂n = h_c u. In the
energy form this is natural: the walls only add R = h_c Σ_walls E Hs Eᵀ, the line
integral of h_c u v, the same for SAT (where the Robin SAT reduces to it) and
projection. R ⪰ 0 and does not depend on k.

Either way, for a constant k_b per block 𝒜 = Σ_b k_b G[b] + R with every piece
G[b] ⪰ 0 (for `:lgl` the sum of the pieces of the block's elements). Returns the
coordinates `x`, `y` of the unknowns, the norm `W`, the pieces `G` (a matrix over
the blocks), the wall term `R` (zero for Dirichlet walls), `Z` (from the unknowns
to the block grid values), the `blocks` (grid and indices into the block grid
values, for plotting; elements for `:lgl`) and, for Robin walls, `wall`: the
quadrature weights along each wall (:xmin, :xmax, :ymin, :ymax) on the unknowns,
for boundary sources and sensors.
"""
function multiblock(acc, xcuts, ycuts, nx, ny; method = :sat, basis = :fd, walls = :dirichlet)
    walls in (:dirichlet, :robin) || error("walls must be :dirichlet or :robin")
    method in (:sat, :projection) || error("method must be :sat or :projection")
    basis == :fd && return layout([sbp_block(acc, xcuts[i], xcuts[i + 1], nx[i]) for i in eachindex(nx)],
                                  [sbp_block(acc, ycuts[j], ycuts[j + 1], ny[j]) for j in eachindex(ny)];
                                  method, walls)
    basis == :lgl || error("basis must be :fd or :lgl")
    # element edges, with the block that owns each element
    function elements(cuts, n)
        edges = [reduce(vcat, [range(cuts[i], cuts[i + 1], length = n[i] + 1)[1:(end - 1)] for i in eachindex(n)]);
                 cuts[end]]
        return edges, reduce(vcat, [fill(i, n[i]) for i in eachindex(n)])
    end
    ex, ox = elements(xcuts, nx)
    ey, oy = elements(ycuts, ny)
    return layout([lgl_block(acc, ex[e], ex[e + 1]) for e in eachindex(ox)],
                  [lgl_block(acc, ey[f], ey[f + 1]) for f in eachindex(oy)]; method, walls, ox, oy)
end

# The multiblock operator for the 1D blocks bx (in x) and by (in y); see multiblock.
# Block (i, j) belongs to the group (ox[i], oy[j]), and G has one piece per group
# (for :lgl the group is the block that the element belongs to). Every block adds its
# small local matrices directly to its group's triplets, so the cost is linear in the
# number of nonzeros, also for thousands of elements.
function layout(bx, by; method, walls = :dirichlet, ox = eachindex(bx), oy = eachindex(by))
    nbx, nby = length(bx), length(by)
    mx, my = length.(getfield.(bx, :x)), length.(getfield.(by, :x))
    len = [mx[i] * my[j] for i in 1:nbx, j in 1:nby]
    offs = reshape(cumsum([0; vec(len)[1:(end - 1)]]), nbx, nby)   # blocks column-major
    Ntot = sum(len)
    node(i, j, a, b) = offs[i, j] + a + (b - 1) * mx[i]           # node (a, b) of block (i, j)
    col(v) = sparse(reshape(v, :, 1))
    unit(n, k) = sparse([k], [1], [1.0], n, 1)
    # side s of block (i, j): the indices of its nodes along the side, the trace E and
    # the normal derivative D as local (block nodes × side nodes) matrices, the norm
    # Hs along the side and β across it
    function side(i, j, s)
        X, Y = bx[i], by[j]
        if s in (:xmin, :xmax)
            a, d = s == :xmin ? (1, X.d0) : (mx[i], X.dN)
            Iy = sparse(1.0I, my[j], my[j])
            return (idx = [node(i, j, a, b) for b in 1:my[j]], E = kron(Iy, unit(mx[i], a)),
                    D = kron(Iy, col(d)), Hs = spdiagm(Y.H), β = X.β)
        end
        b, d = s == :ymin ? (1, Y.d0) : (my[j], Y.dN)
        Ix = sparse(1.0I, mx[i], mx[i])
        return (idx = [node(i, j, a, b) for a in 1:mx[i]], E = kron(unit(my[j], b), Ix),
                D = kron(col(d), Ix), Hs = spdiagm(X.H), β = Y.β)
    end
    opposite = Dict(:xmin => :xmax, :xmax => :xmin, :ymin => :ymax, :ymax => :ymin)
    sym(A, Hs, B) = A * Hs * B' + B * Hs * A'
    trip = [(Int[], Int[], Float64[]) for _ in 1:maximum(ox), _ in 1:maximum(oy)]
    rtrip = (Int[], Int[], Float64[])                     # the Robin wall term R
    wallw = Dict{Symbol, Vector{Float64}}()               # quadrature weights along each wall
    function add!(t, idx, A)                          # local matrix A on the indices idx
        I_, J_, V_ = findnz(A)
        append!(t[1], idx[I_]); append!(t[2], idx[J_]); append!(t[3], V_)
    end
    for j in 1:nby, i in 1:nbx
        g = trip[ox[i], oy[j]]
        own = offs[i, j] .+ (1:len[i, j])
        add!(g, own, kron(spdiagm(by[j].H), bx[i].M) + kron(by[j].M, spdiagm(bx[i].H)))
        for (s, nb, minside) in ((:xmin, (i - 1, j), true), (:xmax, (i + 1, j), false),
                                 (:ymin, (i, j - 1), true), (:ymax, (i, j + 1), false))
            wall = !(1 <= nb[1] <= nbx && 1 <= nb[2] <= nby)
            if wall && walls == :robin                        # h_c ∫ u v along the wall
                S = side(i, j, s)
                add!(rtrip, own, h_c * S.E * S.Hs * S.E')
                get!(() -> zeros(Ntot), wallw, s)[S.idx] .+= diag(S.Hs)
                continue
            end
            method == :projection && continue                 # walls removed, interfaces shared
            S = side(i, j, s)
            if wall                                           # Dirichlet
                add!(g, own, (minside ? 1 : -1) * sym(S.E, S.Hs, S.D) + (κ / S.β) * S.E * S.Hs * S.E')
            else                                              # interface, on [own; neighbour side]
                nbr = side(nb..., opposite[s]).idx
                ms = length(nbr)
                Eo, Du = [S.E; spzeros(ms, ms)], [S.D; spzeros(ms, ms)]
                En = [spzeros(len[i, j], ms); sparse(1.0I, ms, ms)]
                J = minside ? En - Eo : Eo - En               # lower block minus upper block
                add!(g, [own; nbr], -sym(J, S.Hs, Du) / 2 + (κ / (4S.β)) * J * S.Hs * J')
            end
        end
    end
    order = [(i, j) for j in 1:nby for i in 1:nbx]               # same as offs
    x = reduce(vcat, [repeat(bx[i].x, my[j]) for (i, j) in order])
    y = reduce(vcat, [repeat(by[j].x, inner = mx[i]) for (i, j) in order])
    w = reduce(vcat, [kron(by[j].H, bx[i].H) for (i, j) in order])
    blocks = [(; x = bx[i].x, y = by[j].x, idx = offs[i, j] .+ (1:len[i, j])) for (i, j) in order]

    if method == :projection
        # the block grids form one global tensor grid: node a of block column i is
        # global column Σ_{i' < i} nx[i'] + a, so shared nodes get the same index
        nx, ny = mx .- 1, my .- 1
        gx(i, a) = sum(nx[1:(i - 1)]; init = 0) + a
        gy(j, b) = sum(ny[1:(j - 1)]; init = 0) + b
        Gx, Gy = sum(nx) + 1, sum(ny) + 1
        # the unknowns: all nodes for Robin walls, the interior ones for Dirichlet walls
        w0 = walls == :robin ? 0 : 1
        dof = LinearIndices((Gx - 2w0, Gy - 2w0))
        dofmap = zeros(Int, Ntot)                               # 0 for the wall nodes (u = 0)
        for (i, j) in order, b in 1:my[j], a in 1:mx[i]
            X, Y = gx(i, a) - w0, gy(j, b) - w0
            checkbounds(Bool, dof, X, Y) && (dofmap[node(i, j, a, b)] = dof[X, Y])
        end
        nd = length(dof)
        # Zᵀ V Z: the triplets mapped to the shared unknowns, wall rows and columns dropped
        reduce_to_dofs((I_, J_, V_)) = (keep = (dofmap[I_] .> 0) .& (dofmap[J_] .> 0);
                                        sparse(dofmap[I_[keep]], dofmap[J_[keep]], V_[keep], nd, nd))
        G = map(reduce_to_dofs, trip)
        rows = findall(>(0), dofmap)
        Z = sparse(rows, dofmap[rows], 1.0, Ntot, nd)
        wd, first_copy = zeros(nd), zeros(Int, nd)              # ZᵀWZ, one block node per unknown
        for p in rows
            wd[dofmap[p]] += w[p]
            first_copy[dofmap[p]] == 0 && (first_copy[dofmap[p]] = p)
        end
        wall = Dict(s => (v = zeros(nd); for p in rows; v[dofmap[p]] += ws[p]; end; v) for (s, ws) in wallw)
        return (; x = x[first_copy], y = y[first_copy], W = Diagonal(wd), G, R = reduce_to_dofs(rtrip), Z,
                blocks, wall)
    end
    G = map(t -> sparse(t..., Ntot, Ntot), trip)
    return (; x, y, W = Diagonal(w), G, R = sparse(rtrip..., Ntot, Ntot), Z = sparse(1.0I, Ntot, Ntot), blocks,
            wall = wallw)
end

# GMRES for K X = R with right preconditioner `prec`, one Krylov space per column of
# R but all columns advanced together, so that `prec` (the expensive part) is applied
# to all of them in one call. Returns X and the largest iteration count.
function gmres(K, R, prec; tol = 1e-12, maxit = 100)
    nr = size(R, 2)
    β = [norm(view(R, :, l)) for l in 1:nr]
    V = [complex(R) ./ transpose(β)]               # V[k][:, l]: Arnoldi vector k of column l
    Hm = zeros(ComplexF64, maxit + 1, maxit, nr)
    y = Vector{Vector{ComplexF64}}(undef, nr)
    its = zeros(Int, nr)                           # 0 until the column has converged
    for k in 1:maxit
        Wk = K * prec(V[k])
        for l in 1:nr
            w = view(Wk, :, l)
            if its[l] > 0                          # converged: keep the column at zero
                w .= 0
                continue
            end
            for j in 1:k                           # modified Gram–Schmidt
                Hm[j, k, l] = dot(view(V[j], :, l), w)
                w .-= Hm[j, k, l] .* view(V[j], :, l)
            end
            Hm[k + 1, k, l] = norm(w)
            rhs = [β[l]; zeros(k)]
            yl = Hm[1:(k + 1), 1:k, l] \ rhs
            if norm(Hm[1:(k + 1), 1:k, l] * yl - rhs) <= tol * β[l]
                y[l], its[l] = yl, k
                w .= 0
            else
                w ./= Hm[k + 1, k, l]
            end
        end
        push!(V, Wk)
        all(>(0), its) && break
    end
    any(==(0), its) && error("GMRES did not converge in $maxit iterations")
    Y = reduce(hcat, [sum(y[l][j] * view(V[j], :, l) for j in eachindex(y[l])) for l in 1:nr])
    return prec(Y), maximum(its)
end

# (𝒜 + s W)⁻¹ R, with the iteration count (0 for a direct solve): sparse Cholesky
# of the real SPD 𝒜 + |s| W, exact for real s and a preconditioner for GMRES for
# s = iω (the preconditioned spectrum (λ + iω)/(λ + ω) lies in a half-disc away
# from 0). With `direct`, a sparse LU instead, faster for small systems.
function solve_shifted(A, W, R, s; direct = false)
    direct && return lu(A + s * W) \ R, 0
    C = cholesky(Symmetric(A + abs(s) * W))
    isreal(s) && return C \ R, 0
    nr = size(R, 2)
    # real and imaginary parts of all columns in one solve
    prec(V) = (S = C \ [real(V) imag(V)]; complex.(S[:, 1:nr], S[:, (nr + 1):end]))
    return gmres(A + s * W, R, prec)
end

# the data F(s) = Lᵀ (𝒜 + s W)⁻¹ L and the states U for the load vectors L (one column
# per heater), for each s in svals; the frequencies run in parallel on the Julia
# threads (start Julia with -t auto)
function forward_data(L::AbstractMatrix, W, A; direct = false)
    out = Vector{Any}(undef, length(svals))
    Threads.@threads for k in eachindex(svals)
        U, its = solve_shifted(A, W, L, svals[k]; direct)
        out[k] = (F = transpose(L) * U, U, its)
    end
    return [o for o in out]
end

# the same for the interior heaters on the grid (x, y)
forward_data(x::AbstractVector, y, W, A; direct = false) = forward_data(interior_loads(x, y, W), W, A; direct)
