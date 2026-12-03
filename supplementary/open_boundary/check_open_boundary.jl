# =============================================================================
#  How good an open boundary is the geometric extension of open_boundary.jl? (FD version)
#
#  The data F(s) are all that the inversion and η see, so the check is on F at the truth and at
#  four prior draws, against a brute-force open domain: the same model with a smoothly graded
#  extension (step ratio 1.1, reaching about 200 beyond each wall, u = 0 there).
#    1. the reference against a finer one (ratio 1.05): the reference's own error;
#    2. k = 4, 6, 8, 10, 12 geometric steps h_j = h e^{jπ/√k} (u = 0 at the far ends);
#    3. k = 6 with the far ends insulated or Robin instead of u = 0 (an open boundary should
#       not care which);
#    4. the bounded model (Robin walls), for scale.
#  Printed per frequency: the largest ‖F - F_ref‖₂ over the five θ, in units of the noise σ_ℓ,
#  and the largest relative difference; λ_min(W⁻¹A₀) (inverse iteration, an upper estimate).
#    5. the effectivity η/‖F - F₁‖₂ of three cross ROMs at the five θ, for k = 6 and for the
#       reference: whether the conclusions of open_boundary.jl depend on the extension.
#
#  Run from this folder:   julia -t auto --project=../.. check_open_boundary.jl
# =============================================================================

include("open_boundary.jl")    # the models (the study runs only when open_boundary.jl is the script)

# outward steps h·ratio^j, j = 1, 2, … until they reach L beyond the wall
function graded(ratio, L)
    h, s = 0.05 / OB_R, Float64[]
    while sum(s; init = 0.0) < L
        push!(s, h * ratio^(length(s) + 1))
    end
    return s
end

ω = imag.(svals)
rng = Xoshiro(2)
θs = [[log.(1 .+ c_true)]; [OB_MU .+ OB_SP .* randn(rng, 3) for _ in 1:4]]     # the truth and 4 prior draws
data(m) = [[sol.F for sol in forward_data(m.L, m.W, m.op(exp.(θ) .- 1))] for θ in θs]

println("Reference open domain: graded extension, ratio 1.1, to 200 beyond each wall (u = 0 there)")
ref = fd_model(open = true, steps = graded(1.1, 200.0))
Fref = data(ref)
σ = [OB_EPS * maximum(abs, F) for F in Fref[1]]                 # the noise level at the truth

models = [("reference, ratio 1.05", fd_model(open = true, steps = graded(1.05, 200.0)));
          [("k = $k, u = 0 at far ends", fd_model(open = true, k = k)) for k in (4, 6, 8, 10, 12)];
          ("k = 6, insulated far ends", fd_model(open = true, k = 6, far = :neumann));
          ("k = 6, Robin far ends", fd_model(open = true, k = 6, far = :robin));
          ("bounded (Robin walls)", fd_model(open = false))]

@printf("\n  %-27s %6s %9s %8s   %s   %s\n", "model", "N", "extent", "λ_min", "max over θ of ‖F - F_ref‖₂ / σ_ℓ at ω = " *
        join([@sprintf("%-7.3g", w) for w in ω], " "), "max rel.")
@printf("  %-27s %6d %9.1f %8.3g\n", "reference, ratio 1.1", ref.N, -ref.yext, λmin_est(ref; its = 300))
Fs = Dict{String, Any}()
for (name, m) in models
    F = data(m); Fs[name] = F
    d = [maximum(opnorm(F[t][ℓ] - Fref[t][ℓ]) for t in eachindex(θs)) / σ[ℓ] for ℓ in eachindex(ω)]
    rel = maximum(opnorm(F[t][ℓ] - Fref[t][ℓ]) / opnorm(Fref[t][ℓ]) for t in eachindex(θs), ℓ in eachindex(ω))
    @printf("  %-27s %6d %9.1f %8.3g   %s%s   %8.1e\n", name, m.N, -m.yext, λmin_est(m; its = 300), " "^41,
            join([@sprintf("%-7.1e", x) for x in d], " "), rel)
end

# 5. does the effectivity depend on the extension? cross ROMs at the five θ, k = 6 against the reference
println("\nEffectivity η / ‖F - F₁‖₂ of cross ROMs (median over the five θ), k = 6 against the reference:")
θcross = [[OB_MU]; [OB_MU .+ δ .* (1:3 .== i) for i in 1:3 for δ in (-0.3, 0.3)]]
@printf("  %-18s %-10s %4s   at ω = %s\n", "ROM", "model", "n", join([@sprintf("%-7.3g", w) for w in ω], " "))
for (mname, m, F) in (("k = 6", models[3][2], Fs["k = 6, u = 0 at far ends"]), ("reference", ref, Fref))
    Z = rom_snapshots(m, m.L, θcross)
    for tol in (1e-1, 1e-3, 1e-5)
        R = build_rom(m, m.L, θcross; tol, Z)
        eff = reduce(hcat, [(e = rom_estimate(R, θs[t]); [e.η[ℓ] / opnorm(F[t][ℓ] - e.F1[ℓ]) for ℓ in eachindex(ω)]) for t in eachindex(θs)])
        @printf("  %-18s %-10s %4d   %s\n", @sprintf("cross, tol %.0e", tol), mname, size(R.U, 2),
                join([@sprintf("%-7.2g", median(eff[ℓ, :])) for ℓ in eachindex(ω)], " "))
    end
end
