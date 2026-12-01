# =============================================================================
#  ROM data error over the parameter space θ = (θ₁, θ₂, θ₃) (θᵢ = log(kᵢ/k0)), at one
#  fixed frequency, drawn as three 2D slices: two parameters vary over a grid and the
#  third is fixed at its nominal value. The error is ‖F₁ − F‖ / ‖F‖ between the ROM and
#  the FOM data (4×4 matrices). One FOM solve per grid point: NG² · 3 solves.
#
#  Run from the repository root:   julia -t auto --project=. exploratory/rom_error_slices.jl
# =============================================================================

using LinearAlgebra, SparseArrays, Printf, Plots
include(joinpath(@__DIR__, "..", "forward2d.jl"))   # model, heaters, svals, solve_shifted
include(joinpath(@__DIR__, "..", "rom.jl"))         # build_rom, rom_data

const FREQ = 3            # index into svals: s = svals[FREQ]
const TOL  = 1e-8         # tolerance of the ROM basis (0 keeps every snapshot)
const HALF = 0.5          # half-width of the parameter box around the nominal θ
const NG   = 11           # grid points per parameter

# ---- 1. Same setup and ROM as rom_inversion.jl -------------------------------------------
m = targets_model(4, 1; method = :projection, basis = :lgl, walls = :robin)
L = surface_loads(m)
θ_nom = log.([4.0, 0.6, 2.5])
θ_train = [θ_nom]
for i in 1:3, δ in (-0.3, 0.3)
    push!(θ_train, θ_nom .+ δ .* (1:3 .== i))
end
R = build_rom(m, L, θ_train; tol = TOL)
s = svals[FREQ]
θ_true = log.(1 .+ c_true)

# ---- 2. Error at a parameter point ---------------------------------------------------------
function data_error(θ)
    A = m.op(exp.(θ) .- 1)
    X, _ = solve_shifted(A, m.W, L, s)            # FOM solve for the 4 heaters at s
    F = transpose(L) * X
    F1 = rom_data(R, θ, s)[1]
    return norm(F1 - F) / norm(F)
end

# ---- 3. The three slices ---------------------------------------------------------------------
grid = collect(range(-HALF, HALF, length = NG))
slices = [(1, 2), (1, 3), (2, 3)]
E = [zeros(NG, NG) for _ in slices]               # E[p][b, a]: parameter j on rows, i on columns
t = @elapsed Threads.@threads for idx in 1:(length(slices) * NG^2)
    p, rest = divrem(idx - 1, NG^2)
    ia, ib = rest ÷ NG + 1, rest % NG + 1
    i, j = slices[p + 1]
    θ = copy(θ_nom); θ[i] += grid[ia]; θ[j] += grid[ib]
    E[p + 1][ib, ia] = data_error(θ)
end
@printf("%d FOM solves in %.0f s,  s = %s, ROM n = %d\n", length(slices) * NG^2, t, string(s), size(R.U, 2))
for (p, (i, j)) in enumerate(slices)
    @printf("  slice (θ%d, θ%d): error min %.1e, max %.1e\n", i, j, minimum(E[p]), maximum(E[p]))
end

# ---- 3b. Error on the training cross versus off it -------------------------------------------
# The training points lie on a cross (nominal, and ±0.3 in each θᵢ separately). Compare the
# median error on the cross with the one off it (both parameters 0.2 to 0.3 from nominal),
# and along each axis of the cross.
using Statistics
ia0 = argmin(abs.(grid))
inbox(g) = abs(g) <= 0.31
println("\nmedian error on the cross vs off the cross (|δ| ≤ 0.3):")
for (p, (i, j)) in enumerate(slices)
    cross = [E[p][ib, ia] for ia in 1:NG, ib in 1:NG if (ia == ia0 || ib == ia0) && inbox(grid[ia]) && inbox(grid[ib])]
    off   = [E[p][ib, ia] for ia in 1:NG, ib in 1:NG if abs(grid[ia]) >= 0.19 && abs(grid[ib]) >= 0.19 &&
             inbox(grid[ia]) && inbox(grid[ib])]
    axis_i = [E[p][ia0, ia] for ia in 1:NG if inbox(grid[ia])]
    axis_j = [E[p][ib, ia0] for ib in 1:NG if inbox(grid[ib])]
    @printf("  slice (θ%d,θ%d): cross %.1e | off %.1e | ratio %.0f | axis θ%d %.1e, axis θ%d %.1e\n",
            i, j, median(cross), median(off), median(off) / median(cross), i, median(axis_i), j, median(axis_j))
end

# ---- 4. Plot ---------------------------------------------------------------------------------
lo = log10(minimum(minimum.(E)) + 1e-17); hi = log10(maximum(maximum.(E)))
fig = plot(layout = (1, 4), size = (1950, 470), left_margin = 6Plots.mm, bottom_margin = 5Plots.mm)

# panel 1: the medium, with the targets D_i (conductivity k_i = k₀(1 + c_i), θ_i = log(k_i/k₀)) and the heaters
sub = ["₁", "₂", "₃"]
colors = [:royalblue, :seagreen, :darkorange]
plot!(fig[1], xlim = (-0.06, 1.06), ylim = (-0.06, 1.14), aspect_ratio = 1, legend = false,
      title = "Medium, targets and heaters", xlabel = "x", ylabel = "y")
for x in xcuts; plot!(fig[1], [x, x], [0, 1], color = :lightgray, lw = 0.6); end        # the 5 × 5 blocks
for y in ycuts; plot!(fig[1], [0, 1], [y, y], color = :lightgray, lw = 0.6); end
plot!(fig[1], [0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color = :black, lw = 1.5)               # the walls (Robin)
for (i, (x0, x1, y0, y1)) in enumerate(targets)
    plot!(fig[1], [x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], seriestype = :shape, fillcolor = colors[i],
          fillalpha = 0.35, linecolor = :black, lw = 1)
    annotate!(fig[1], (x0 + x1) / 2, (y0 + y1) / 2,
              text("D$(sub[i]):  θ$(sub[i])\nk = $(round(1 + c_true[i], digits = 2)) k₀", 8, :black))
end
annotate!(fig[1], 0.74, 0.62, text("background\nk = k₀", 8, :gray30))
scatter!(fig[1], [h[1] for h in heaters], fill(1.0, 4), marker = :star5, ms = 9, color = :red)
for (l, h) in enumerate(heaters)
    annotate!(fig[1], h[1], 1.075, text("heater $l", 8, :red))
end

for (p, (i, j)) in enumerate(slices)
    ax = fig[p + 1]
    heatmap!(ax, θ_nom[i] .+ grid, θ_nom[j] .+ grid, log10.(E[p] .+ 1e-17), c = :viridis, clims = (lo, hi),
             xlabel = "θ$(sub[i])", ylabel = "θ$(sub[j])", title = "log₁₀ error, θ$(sub[6 - i - j]) = nominal", aspect_ratio = 1)
    # the training points that lie in this slice (the third coordinate is nominal)
    tp = [θ for θ in θ_train if abs(θ[6 - i - j] - θ_nom[6 - i - j]) < 1e-12]
    scatter!(ax, [θ[i] for θ in tp], [θ[j] for θ in tp], color = :white, markerstrokecolor = :black, ms = 6,
             label = p == 1 ? "training points" : "")
    scatter!(ax, [θ_true[i]], [θ_true[j]], marker = :x, color = :red, ms = 7, label = p == 1 ? "θ_true (projected)" : "")
end
out = joinpath(@__DIR__, "rom_error_slices.png")
savefig(fig, out); println(out)
display(fig)
