# =============================================================================
#  Deterministic ROM inversion, following slide 9 (parametric Galerkin ROM).
#
#  Same problem as fom_inversion.jl, but Gauss–Newton runs on a
#  small reduced-order model (ROM) instead of the full model (FOM):
#
#      FOM:  F(s; c)  = Lᵀ (A(c) + s W)⁻¹ L        N ≈ 6500 unknowns
#      ROM:  F₁(s; c) = Brᵀ (H(c) + s I)⁻¹ Br      n = a few hundred unknowns
#
#  with A(c) = A₀ + Σᵢ cᵢ Aᵢ,  H(c) = H₀ + Σᵢ cᵢ Hᵢ,  Hᵢ = Uᵀ Aᵢ U,  Br = Uᵀ L.
#  L are the heater loads (the slide's B), W the diagonal mass matrix of the grid.
#
#  Run from this folder:   julia -t auto --project=. rom_inversion.jl
#  Needs the truth data written by fom_inversion.jl.
# =============================================================================

using LinearAlgebra, Printf, Serialization
include("forward2d.jl")   # model, heaters, svals, forward_data
include("rom.jl")         # build_rom, rom_data

# ---- 1. Full model and data ----------------------------------------------------
m = targets_model(4, 1; method = :projection, basis = :lgl, walls = :robin)   # the FOM of fom_inversion.jl
L = surface_loads(m)                              # heater loads, N × 4 (one column per heater)
truth_file = joinpath(@__DIR__, "results", "truth_sharp_robin_top.jls")
isfile(truth_file) || error("run fom_inversion.jl first, it writes the truth data to $truth_file")
truth = deserialize(truth_file)
get(truth.settings, :a_heater, nothing) == a_heater ||
    error("the truth data in $truth_file are for other heaters: run fom_inversion.jl first")
d = truth.F                     # d[ℓ]: 4×4 noise-free data at s = svals[ℓ]
θ_true    = log.(1 .+ c_true)                     # parameters θᵢ = log(kᵢ/k0), so cᵢ = e^θᵢ - 1
θ_nominal = log.([4.0, 0.6, 2.5])                 # manufacturing values: training centre and start
c(θ) = exp.(θ) .- 1

# ---- 2. Offline: snapshots → basis U → small matrices (build_rom in rom.jl) ------
# Training points: the nominal θ and a step of ±0.3 in each θᵢ separately (7 points).
θ_train = [θ_nominal]
for i in 1:3, δ in (-0.3, 0.3)
    push!(θ_train, θ_nominal .+ δ .* (1:3 .== i))
end
R = build_rom(m, L, θ_train)                      # one FOM solve per training point and frequency

# ---- 3. Online: ROM data and Jacobian (rom_data in rom.jl), cost independent of N -
rom(θ, s) = rom_data(R, θ, s)                     # F₁(s; c(θ)) and [∂F₁/∂cᵢ]

# ---- 4. Residuals r(θ) and Jacobian J = dr/dθ -----------------------------------
# One residual per frequency ℓ and upper-triangle entry j ≤ l (F is symmetric),
# divided by w_ℓ = max|d_ℓ| so all frequencies count on the same relative scale.
# Real and imaginary parts stacked: a real least-squares problem in θ.
entries = [(j, l) for l in 1:4 for j in 1:l]
function residual(θ)
    r, J = ComplexF64[], Vector{ComplexF64}[]
    for (ℓ, s) in enumerate(svals)
        F1, dF = rom(θ, s)
        w = maximum(abs, d[ℓ])
        for (j, l) in entries
            push!(r, (F1[j, l] - d[ℓ][j, l]) / w)
            push!(J, [dF[i][j, l] * exp(θ[i]) / w for i in 1:3])   # chain rule: ∂cᵢ/∂θᵢ = e^θᵢ
        end
    end
    J = permutedims(reduce(hcat, J))              # one row per residual
    return [real(r); imag(r)], [real(J); imag(J)]
end

# ---- 5. Gauss–Newton: θ ← θ - (JᵀJ)⁻¹ Jᵀ r until the step is negligible -----------
function gauss_newton(θ; maxit = 20)
    for it in 0:maxit
        r, J = residual(θ)
        @printf("  step %2d   misfit %.3e   k/k0 = %s\n", it, sum(abs2, r),
                join([@sprintf("%.4f", k) for k in exp.(θ)], "  "))
        Δθ = -(J \ r)                             # least-squares solve of J Δθ = -r
        θ = θ + Δθ
        norm(Δθ) < 1e-10 && return θ
    end
    return θ
end

@printf("ROM: n = %d basis vectors from %d FOM solves (FOM: N = %d unknowns)\n",
        size(R.U, 2), length(θ_train) * length(svals), size(R.U, 1))
println("Gauss–Newton with the ROM, from the nominal values:")
θ = gauss_newton(copy(θ_nominal))

# ---- 6. Result, and the ROM checked against the FOM at the estimate -------------
for i in 1:3
    @printf("target %d: k/k0 = %.4f (true %.4f, error %+.2f %%)\n",
            i, exp(θ[i]), exp(θ_true[i]), 100 * (exp(θ[i] - θ_true[i]) - 1))
end
F_fom = [sol.F for sol in forward_data(L, m.W, m.op(c(θ)))]     # one FOM solve per frequency
rom_err = maximum(norm(rom(θ, s)[1] - F_fom[ℓ]) / norm(F_fom[ℓ]) for (ℓ, s) in enumerate(svals))
@printf("ROM vs FOM data at the estimate: largest relative error %.1e\n", rom_err)
