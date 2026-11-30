# =============================================================================
#  Coverage over noise draws (verification, section 3.6). For each data set (noise seeds
#  NOISE_SEEDS, default 512:521): whether the 90 % credible intervals contain the truth, and
#  z_i = (θ_i^true - mean_i) / sd_i, for
#    - the FOM posterior by its Laplace approximation (far_setup in rom_far.jl: the saved run for
#      seed 512, Gauss–Newton for the other seeds), and
#    - the posteriors in the saved results of rom_l1l2.jl (equal-tailed intervals of the chains;
#      run rom_l1l2.jl with the same NOISE_SEEDS first).
#  Printed per posterior: coverage per component (of the number of data sets), the number of data
#  sets where all three intervals contain the truth, and the mean and sd of z over the data sets.
#  Nothing is recomputed except the FOM Gauss–Newton (a few FOM evaluations per seed).
#
#  Run from this folder:   julia --project=. noise_coverage.jl
#  Env: NOISE_SEEDS (default "512:521").
# =============================================================================

haskey(ENV, "NOISE_SEEDS") || (ENV["NOISE_SEEDS"] = "512:521")
ENV["ROM_FAR"] = "none"
include("rom_far.jl")      # far_setup, far_out, NOISE_SEEDS

const Z90 = 1.6448536269514722            # 95 % quantile of N(0, 1): 90 % intervals

# per posterior name: per seed (covers::Vector{Bool}, z::Vector{Float64})
cov = Dict{String, Vector{Any}}()
order = String[]
add!(name, covers, z) = (haskey(cov, name) || (push!(order, name); cov[name] = Any[]); push!(cov[name], (covers, z)))

θ_true = nothing
for seed in NOISE_SEEDS
    S = far_setup(seed)
    global θ_true = S.θ_true
    m, sd = S.rn.θ_map_fom, sqrt.(diag(S.rn.Σ_laplace_fom))
    z = (S.θ_true .- m) ./ sd
    add!("FOM, Laplace approximation", abs.(z) .<= Z90, z)
    file = far_out(joinpath(@__DIR__, "results", "rom_l1l2.jls"), seed)
    isfile(file) || (println("  noise seed $seed: no results of rom_l1l2.jl ($file)"); continue)
    for r in deserialize(file).results, (vname, ch) in r.chains
        mc, sc = vec(mean(ch, dims = 2)), vec(std(ch, dims = 2))
        add!("$vname, $(r.name) (n = $(r.n))", [quantile(ch[i, :], 0.05) ≤ S.θ_true[i] ≤ quantile(ch[i, :], 0.95) for i in 1:3],
             (S.θ_true .- mc) ./ sc)
    end
end

@printf("\nCoverage of the truth by the 90 %% credible intervals over the noise draws (seeds %s)\n", join(NOISE_SEEDS, ", "))
@printf("  %-44s %-14s %-10s %-24s %-20s\n", "posterior", "θ₁ θ₂ θ₃", "all three", "mean z", "sd of z")
for name in order
    rows = cov[name]; K = length(rows)
    C = reduce(hcat, first.(rows)); Z = reduce(hcat, last.(rows))
    @printf("  %-44s %-14s %-10s %-24s %-20s\n", name, join(["$(sum(C[i, :]))/$K" for i in 1:3], " "),
            "$(count(all, eachcol(C)))/$K", join([@sprintf("%+.2f", mean(Z[i, :])) for i in 1:3], " "),
            join([@sprintf("%.2f", K > 1 ? std(Z[i, :]) : NaN) for i in 1:3], " "))
end
