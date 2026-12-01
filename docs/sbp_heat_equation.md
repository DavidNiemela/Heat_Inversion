# From the SBP formulation of the heat equation to the solution formula

Notation follows `forward2d.jl` and `sbp_operators.jl`. Bold-free: matrices are capitals, vectors are lowercase.

## 1. The continuous problem

On the unit box $\Omega=(0,1)^2$, in the frequency domain ($s = i\omega$ for lock-in data, or $s$ real):

$$
s\,u_\ell - \nabla\!\cdot(k\nabla u_\ell) = b_\ell \quad\text{in }\Omega,\qquad \ell=1,\dots,4 ,
$$

with the conductivity piecewise constant, $k = k_0\big(1+\sum_i c_i\chi_{D_i}\big)$ for the three target rectangles $D_i$. Walls are either

- Dirichlet, $u=0$ (a heat sink), or
- Robin, $-k\,\partial_n u = h_c u$ (heat loss to the air).

Each heater $\ell$ is also a sensor. The data is the symmetric $4\times4$ matrix

$$
F_{j\ell}(s) = \int_\Omega b_j\,u_\ell\,dx .
$$

(For surface heaters on the top wall, the heater is a flux $q_\ell$ entering through $-k\partial_n u = h_c u - q_\ell$, and the sensor reads $\int q_j u\,ds$.)

## 2. Weak form

Multiply by a test function $v$, integrate by parts, and use the Robin condition. For all $v$:

$$
\underbrace{\int_\Omega k\,\nabla u\cdot\nabla v + h_c\!\int_{\partial\Omega}\! u v}_{a(u,v)} \;+\; s\!\int_\Omega u v \;=\; \int_\Omega b\,v \;\;(+\int_{\partial\Omega} q\,v\ \text{for surface heaters}).
$$

The Robin term is natural: it only adds the boundary integral $h_c\int uv$. For Dirichlet walls it is absent and $v=0$ on $\partial\Omega$ instead.

The bilinear form $a$ is symmetric and positive. The SBP discretization is built to keep exactly this structure.

## 3. SBP operators in 1D

On a grid of $m$ nodes $x_1,\dots,x_m$ of one block, an SBP operator comes with three matrices:

| Matrix | Meaning |
|---|---|
| $H$ | diagonal, positive: quadrature weights, $u^\top H v\approx\int uv$ |
| $M=M^\top\succeq0$ | stiffness: $u^\top M v\approx\int u'v'$ (for the LGL basis, $M=D_1^\top H D_1$) |
| $d_0,\ d_N$ | rows approximating $u'$ at the two end points |

and the second-derivative operator satisfies

$$
H D_2 = -M - e_0 d_0^\top + e_N d_N^\top .
$$

Here $e_0$ and $e_N$ select the end nodes. This is the discrete counterpart of integration by parts,

$$
\int_0^1 u\,v'' = -\int_0^1 u'v' - u(0)v'(0) + u(1)v'(1),
\qquad
u^\top H D_2 v = -u^\top M v - u_0\,(d_0^\top v) + u_N\,(d_N^\top v).
$$

The `:fd` basis uses the Mattsson–Nordström finite-difference operators, and `:lgl` uses Legendre–Gauss–Lobatto elements.

## 4. 2D blocks by tensor products

The box is cut along every target edge into $5\times5$ rectangular blocks. On block $b$ with 1D operators $(H_x,M_x)$ and $(H_y,M_y)$, the nodes are ordered with $x$ fastest, and

$$
W_b = H_y\otimes H_x
\qquad(\text{mass: } u^\top W_b v\approx\textstyle\int_b uv),
$$

$$
V_b = H_y\otimes M_x + M_y\otimes H_x
\qquad(\text{stiffness at } k=1:\ u^\top V_b v\approx\textstyle\int_b\nabla u\cdot\nabla v).
$$

$W$ is the block-diagonal assembly of the $W_b$ (diagonal). Since $k$ is constant on a block, its stiffness is $k_b V_b$.

## 5. Boundary and interface conditions

Two ways of coupling the blocks and imposing the walls (`method` in `multiblock`):

- **`:sat`** (simultaneous approximation terms). Symmetric penalty terms are added on each side of each block, in the normal direction. At a Dirichlet wall:

  $$\pm\big(E\,H_s\,D^\top + D\,H_s\,E^\top\big) + \tfrac{\kappa}{\beta}\,E H_s E^\top ,$$

  and at an interface, the corresponding symmetric consistency and penalty terms on $[u]=u_L-u_R$ and $\{k\,u'\}$. Here $E$ is the trace, $D$ the normal derivative, $H_s$ the norm along the side, $\beta$ the SBP borrowing constant, and $\kappa=2$ a safety factor. The penalties are large enough that each term stays positive semidefinite.

- **`:projection`**. The conditions that do not involve $k$, namely $u=0$ at the walls and $u$ continuous across interfaces, are imposed by projection $u=Z\tilde u$. Copies of a shared interface node become one unknown. The pieces become $Z^\top V_b Z$ and the norm $Z^\top W Z$ (still diagonal). Flux continuity $k_L\partial u_L = k_R\partial u_R$ then holds naturally, as in conforming finite elements.

For **Robin walls**, in both cases the boundary only adds

$$
R = h_c\sum_{\text{walls}} E\,H_s\,E^\top \succeq 0 ,
$$

the discrete $h_c\int uv$. It does not depend on $k$.

## 6. The assembled operator

Collecting the blocks, with one positive semidefinite piece $G_b$ per block:

$$
\mathcal A(c) = \sum_b k_b\,G_b + R
= \underbrace{k_0\sum_b G_b + R}_{\mathcal A_0}\;+\;\sum_{i=1}^{3} c_i\,\underbrace{k_0\,G_{D_i}}_{\mathcal A_i},
$$

so $\mathcal A$ is **affine in $c$**, symmetric, $\mathcal A_0\succ0$, and $\mathcal A_i\succeq0$. In the code this is `m.op(c)`, with `A0` and `Ai`. For $k_i=k_0(1+c_i)$ with $c_i>-1$, $\mathcal A(c)\succ0$.

The inversion uses $\theta_i=\log(k_i/k_0)$, so $c=e^{\theta}-1$.

## 7. The semi-discrete system

The discrete weak form says $v^\top\big(\mathcal A + sW\big)u = v^\top(\text{load})$ for all $v$, so for each heater $\ell$:

$$
\boxed{\;(\mathcal A(c) + sW)\,u_\ell = W b_\ell = L_\ell\;}
$$

- **Interior heaters:** $b_\ell$ is the Gaussian blob at $(x_\ell, 0.9)$ evaluated at the nodes, and the load is $L_\ell=Wb_\ell$ (`interior_loads`).
- **Surface heaters (Robin walls):** the load is $L_\ell=\int q_\ell v\,ds$, i.e. the top-wall quadrature weights times the Gaussian flux profile (`surface_loads`).

In matrix form with $L=[L_1,\dots,L_4]$ ($N\times4$) and $U=[u_1,\dots,u_4]$: $(\mathcal A(c)+sW)U=L$.

Equivalently, with the operator $W^{-1}\mathcal A$ (self-adjoint in the $W$ inner product): $(W^{-1}\mathcal A + s)u_\ell = b_\ell$.

## 8. The solution formula

Solving and applying the sensors, $F_{j\ell}=L_j^\top u_\ell$:

$$
\boxed{\;F(s;c) = L^\top\big(\mathcal A(c) + sW\big)^{-1}L\;}\qquad(4\times4)
$$

Equivalently, $F_{j\ell}=b_j^\top W\,(W^{-1}\mathcal A+s)^{-1}b_\ell$, the discrete version of $\int b_j u_\ell$.

**Why $F$ is symmetric.** $\mathcal A$ and $W$ are symmetric, so $\mathcal A+sW$ is complex symmetric (not Hermitian for $s=i\omega$). Then $L_j^\top(\mathcal A+sW)^{-1}L_\ell = L_\ell^\top(\mathcal A+sW)^{-1}L_j$, so $F_{j\ell}=F_{\ell j}$. Only the upper triangle (10 entries) is independent, per frequency.

**Why the sensor reuses the load.** Heaters and sensors are the same functions, so one matrix $L$ plays both roles. This is what gives the symmetry above.

## 9. How it is computed (`solve_shifted`, `forward_data`)

- **Real $s$:** $\mathcal A+sW$ is real symmetric positive definite, so a sparse Cholesky solve is exact.
- **$s=i\omega$:** the complex matrix is solved by GMRES, preconditioned by the Cholesky factor of the real SPD matrix $\mathcal A+|s|W$. The preconditioned eigenvalues $(\lambda+i\omega)/(\lambda+\omega)$ lie in a half-disc away from $0$, so GMRES converges in few iterations.
- The frequencies run in parallel on the Julia threads. Each solve handles all four heaters (four right-hand sides) at once.

## 10. Sensitivity (what the inversion needs)

Let $Y=(\mathcal A(c)+sW)^{-1}L$. Since $\partial_{c_i}\mathcal A=\mathcal A_i$,

$$
\frac{\partial F}{\partial c_i} = -\,Y^\top\mathcal A_i\,Y ,
$$

where the adjoint states equal the forward states because the problem is symmetric. This is why $\mathcal A_i$ being separate from $W$ matters: the derivatives need only products with the fixed matrices $\mathcal A_i$.

## 11. The reduced-order model (`rom.jl`)

The FOM costs one sparse solve with $N=6561$ unknowns per frequency and per $c$. The ROM replaces it by a Galerkin projection on a small space, built once offline from FOM solves.

### 11.1 Galerkin projection

Look for $u_\ell\approx U\tilde u_\ell$ with $U\in\mathbb R^{N\times n}$, $n\ll N$, and require the residual of $(\mathcal A(c)+sW)u=L$ to be orthogonal to $\operatorname{range}(U)$:

$$
U^\top(\mathcal A(c)+sW)\,U\,\tilde u = U^\top L .
$$

Choose $U$ to be **$W$-orthonormal**, $U^\top WU=I$. Then $U^\top(sW)U=sI$ and

$$
\boxed{\;F_1(s;c) = B_r^\top\big(H(c)+sI\big)^{-1}B_r\;}
\qquad
H(c)=H_0+\sum_{i=1}^{3}c_iH_i,\quad
H_i=U^\top\mathcal A_iU,\quad B_r=U^\top L .
$$

- $B_r$ is $n\times4$ and each $H_i$ is $n\times n$, computed once.
- $F_1=L^\top U\tilde u = L^\top u_{\text{ROM}}$, the same sensor as in the FOM.
- Because $\mathcal A(c)$ is affine in $c$, $H(c)$ is assembled online in $O(3n^2)$ for any new $c$. The cost of a ROM evaluation does not depend on $N$.
- The derivatives keep the FOM form, with $Y=(H+sI)^{-1}B_r$: $\ \partial F_1/\partial c_i=-Y^\top H_iY$ (`rom_data`).

### 11.2 Building $U$ (`build_rom`)

**Step 1, snapshots.** For every training point $\theta^\star$ in `θ_train` (with $c^\star=e^{\theta^\star}-1$) and every frequency $s$ in `svals`, solve the FOM

$$
X_{\theta^\star,s} = \big(\mathcal A(c^\star)+sW\big)^{-1}L \qquad (N\times4).
$$

The complex solutions are split into real and imaginary parts, $\operatorname{Re}X$ and $\operatorname{Im}X$, so that the basis $U$ is real. For real $s$ the imaginary part is zero and is dropped later.

**Step 2, add the loads.** The list of snapshots starts with

$$
X_0 = W^{-1}L = [\,b_1,\dots,b_4\,],
$$

the heater profiles themselves (`X = [m.W \ L]`, since $L=Wb$ and $W$ is diagonal, so $W\backslash L$ only divides row $i$ by $W_{ii}$).

**Step 3, $W$-orthonormalise.** Stack all snapshots into $X$ and scale to the Euclidean setting,

$$
Z = W^{1/2}X ,
$$

drop the zero columns, and normalise every column to unit length so that each snapshot counts equally. A QR factorization $Z=QR$ gives $Q$ with $Q^\top Q=I$, and

$$
U = W^{-1/2}Q \quad\Longrightarrow\quad U^\top WU = Q^\top Q = I .
$$

Working with $W^{1/2}X$ is what makes the Euclidean QR produce a $W$-orthonormal basis. $W$ is diagonal, so $W^{\pm1/2}$ is cheap.

**Step 4, small matrices.** $H_0=U^\top\mathcal A_0U$, $H_i=U^\top\mathcal A_iU$, $B_r=U^\top L$.

### 11.3 Truncation with `tol`

With `tol = 0` every snapshot is kept, so $n=4+(\#\text{snapshot columns})$ before the zero columns are dropped. With `tol > 0`:

1. The loads (the first 4 columns of $Z$) always stay. Take $Q_L$ = their orthonormal basis.
2. Remove what the loads already explain from all other snapshots, $S=Z_{\text{rest}}-Q_LQ_L^\top Z_{\text{rest}}$.
3. A **pivoted QR** of $S$ picks the snapshot worst represented so far. The diagonal entry $|R_{kk}|$ is its unexplained part.
4. Stop when $|R_{kk}|\le \texttt{tol}$, i.e. when every snapshot is represented to relative accuracy `tol` (in the $W$-norm).
5. Orthonormalise the loads together with the chosen snapshots, and set $U=W^{-1/2}Q$ as before.

A larger `tol` gives a smaller basis and a less accurate ROM.

### 11.4 Why the loads $W^{-1}L$ are in the space

The ROM load is $B_r=U^\top L=U^\top Wb$, the coordinates of the $W$-projection of the heater profile $b$ onto $\operatorname{range}(U)$. If $b\in\operatorname{span}(U)$ then $UU^\top Wb=b$, i.e. $b=UB_r$. This is the condition $B=UB_r$ of the slides.

It is **not** needed for the Galerkin ROM to be defined or accurate. Write the problem as $Ku=b$ with $K=W^{-1}\mathcal A+s$ and let $P=UU^\top W$. The Galerkin solution satisfies $PKu_r=Pb$, hence $PKe=0$ for $e=u-u_r$ whether or not $Pb=b$, and the error is governed by how well $\operatorname{range}(U)$ approximates $u$. For the data, $F-F_1=b^\top We$ is quadratic in $e$, again without any assumption on $b$.

What the condition does give:

1. **Exact large-$s$ limit.** The FOM has $F\approx b^\top Wb/s$, the ROM has $B_r^\top B_r/s$, and $B_r^\top B_r=b^\top WUU^\top Wb$ equals $b^\top Wb$ only if $b\in\operatorname{span}(U)$.
2. **The standard projection setting.** The input is exactly representable, $b=UB_r$, so the ROM is the exact projection of the full system.
3. **Robustness.** For large $s$ the snapshots are close to $b/s$, since

   $$
   (\mathcal A+sW)^{-1}L\;\approx\;\frac{1}{s}\,W^{-1}L=\frac{b}{s},
   $$

   so $b$ is nearly in the span already. The code adds it explicitly (4 columns), and with `tol > 0` it forces the loads to survive the truncation.

### 11.5 Offline and online cost

| Stage | Work |
|---|---|
| Offline | one FOM solve (4 right-hand sides) per pair $(\theta^\star,s)$, then one QR of an $N\times(\text{a few hundred})$ matrix and the products $U^\top\mathcal A_iU$ |
| Online | one $n\times n$ solve per $(c,s)$, independent of $N$ |

This is what makes the ROM useful inside Gauss–Newton and MCMC, where $F$ and its derivatives are needed thousands of times.
