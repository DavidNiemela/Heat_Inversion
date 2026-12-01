# =============================================================================
#  Temperature snapshots for the report: the FOM states u_ℓ(s; c_true) of one heater
#  at a low, a middle and a high frequency, on the 81 × 81 grid of the FOM.
#  Writes the pgfplots table snap_fields.dat (x, y and log10 |u|/max|u| per frequency,
#  one scanline per grid row, separated by empty lines) to OUTDIR, and a quick
#  preview heat_snapshots.png here.
#
#  Run from this folder:   julia -t auto --project=. heat_snapshots.jl [OUTDIR] [HEATER]
#  (default OUTDIR figdata, HEATER 1; env SNAP_FREQS, e.g. "1,5,8", picks the frequencies)
#  The report's Fig. (fig_snapshots.tex) uses the defaults.
# =============================================================================

using LinearAlgebra, Printf, Plots
include("forward2d.jl")

const OUT = length(ARGS) ≥ 1 ? ARGS[1] : joinpath(@__DIR__, "figdata")
const HEATER = length(ARGS) ≥ 2 ? parse(Int, ARGS[2]) : 1
const FREQS = parse.(Int, split(get(ENV, "SNAP_FREQS", "1,5,8"), ","))   # indices into svals: ω = 1, 10^{12/7} ≈ 52, 10³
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

mkpath(OUT)
open(joinpath(OUT, "snap_fields.dat"), "w") do io
    println(io, "x y ", join(["a$j" for j in eachindex(FREQS)], " "))
    for j in 1:ny
        for i in 1:nx
            println(io, @sprintf("%.5f %.5f ", xs[i], ys[j]), join([@sprintf("%.4f", f[i, j]) for f in fields], " "))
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
