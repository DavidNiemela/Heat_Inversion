# =============================================================================
#  Temperature snapshots for the report: the FOM states u_ℓ(s; c_true) of one heater
#  at a low, a middle and a high frequency, on the 81 × 81 grid of the FOM, and a few
#  columns of the ROM basis U of the cross ROM around the prior mean μ (snapshots at μ
#  and μ ± 0.3 eᵢ, as in the experiments) with tol = 0: U is then the QR of the
#  snapshots in training order, so a column is the part of its snapshot that the earlier
#  snapshots do not explain; the columns of the snapshots at μ ± 0.3 eᵢ concentrate on Dᵢ.
#  Writes the pgfplots table snap_fields.dat (x, y, log10 |u|/max|u| per frequency a1…,
#  and the basis columns b1…, scaled by their 99th percentile of |U[:, k]| and clipped to
#  [-1, 1]; one scanline per grid row, separated by empty lines) to OUTDIR, and quick
#  previews heat_snapshots.png and heat_snapshots_modes.png here.
#
#  Run from this folder:   julia -t auto --project=. heat_snapshots.jl [OUTDIR] [HEATER]
#  (default OUTDIR figdata, HEATER 1; env SNAP_FREQS, e.g. "1,5,8", picks the frequencies
#  and SNAP_MODES, e.g. "73,201,329", the basis columns)
#  The report's Fig. 1 (fig_snap_a/b/c.tex, columns a*) and Fig. 2 (fig_snap_d/e/f.tex, columns b*)
#  use the defaults.
# =============================================================================

using LinearAlgebra, Printf, Plots, Statistics
include("forward2d.jl")
include("rom.jl")

const OUT = length(ARGS) ≥ 1 ? ARGS[1] : joinpath(@__DIR__, "figdata")
const HEATER = length(ARGS) ≥ 2 ? parse(Int, ARGS[2]) : 1
const FREQS = parse.(Int, split(get(ENV, "SNAP_FREQS", "1,5,8"), ","))   # indices into svals: ω = 1, 10^{12/7} ≈ 52, 10³
# columns of U: each training point adds 64 (8 frequencies × 4 heaters × Re, Im) after the 4 loads, so
# 73, 201, 329 are Im u_1(ω = 1) of the snapshots at μ - 0.3 e₁, μ - 0.3 e₂, μ - 0.3 e₃: on D1, D2, D3
const MODES = parse.(Int, split(get(ENV, "SNAP_MODES", "73,201,329"), ","))
const FLOOR = -5.0                       # log10 |u|/max|u| is cut at this value

m = targets_model(4, 1; method = :projection, basis = :lgl, walls = :robin)
L = surface_loads(m)
A = m.op(c_true)

# the global tensor grid: with Robin walls the unknowns are all grid nodes, x fastest
xs, ys = sort(unique(round.(m.x, digits = 12))), sort(unique(round.(m.y, digits = 12)))
nx, ny = length(xs), length(ys)
@assert nx * ny == length(m.x)
ix = [searchsortedfirst(xs, round(x, digits = 12)) for x in m.x]
iy = [searchsortedfirst(ys, round(y, digits = 12)) for y in m.y]
grid(v) = (G = zeros(nx, ny); for p in eachindex(v); G[ix[p], iy[p]] = v[p]; end; G)

fields = map(FREQS) do k
    u = solve_shifted(A, m.W, L[:, HEATER:HEATER], svals[k])[1][:, 1]
    a = abs.(u)
    max.(log10.(a ./ maximum(a)), FLOOR) |> grid
end

# the basis of the cross ROM around μ = log(1 + 0.9 c_true) (the prior mean of the experiments), tol = 0
μ = log.(1 .+ 0.9 .* c_true)
θ_train = [[μ]; [μ .+ δ .* (1:3 .== i) for i in 1:3 for δ in (-0.3, 0.3)]]
U = build_rom(m, L, θ_train).U
println("cross ROM around μ, tol = 0: n = ", size(U, 2))
clipnorm(u) = clamp.(u ./ quantile(abs.(u), 0.99), -1, 1)
modes = [grid(clipnorm(U[:, k])) for k in MODES]

mkpath(OUT)
open(joinpath(OUT, "snap_fields.dat"), "w") do io
    println(io, "x y ", join(["a$j" for j in eachindex(FREQS)], " "), " ", join(["b$j" for j in eachindex(MODES)], " "))
    for j in 1:ny
        for i in 1:nx
            println(io, @sprintf("%.5f %.5f ", xs[i], ys[j]), join([@sprintf("%.4f", f[i, j]) for f in [fields; modes]], " "))
        end
        println(io)
    end
end
println("wrote ", joinpath(OUT, "snap_fields.dat"), "  (heater $HEATER, ω = ",
        join([@sprintf("%.3g", imag(svals[k])) for k in FREQS], ", "), ")")

# preview
ps = [heatmap(xs, ys, permutedims(f); c = :viridis, clims = (FLOOR, 0), aspect_ratio = 1, xlims = (0, 1), ylims = (0, 1),
              title = @sprintf("ω = %.3g", imag(svals[k])), colorbar = j == length(FREQS))
      for (j, (f, k)) in enumerate(zip(fields, FREQS))]
for p in ps, (x0, x1, y0, y1) in targets
    plot!(p, [x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color = :white, lw = 1, label = "")
end
savefig(plot(ps..., layout = (1, length(ps)), size = (1300, 420)), joinpath(@__DIR__, "heat_snapshots.png"))
qs = [heatmap(xs, ys, permutedims(f); c = :balance, clims = (-1, 1), aspect_ratio = 1, xlims = (0, 1), ylims = (0, 1),
              title = "U[:, $k]", colorbar = false) for (f, k) in zip(modes, MODES)]
for p in qs, (x0, x1, y0, y1) in targets
    plot!(p, [x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color = :black, lw = 1, label = "")
end
savefig(plot(qs..., layout = (1, length(qs)), size = (1300, 450)), joinpath(@__DIR__, "heat_snapshots_modes.png"))
