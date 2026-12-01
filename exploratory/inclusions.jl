# =============================================================================
#  Random samples of inclusions on a block lattice: the unit box is divided into
#  n × n blocks, and each sample has q inclusions, each a set of whole blocks (a
#  rectangle, an L-shape: a rectangle with one corner cut away, or a staircase
#  disk) with its own conductivity k_i = k0 (1 + c_i). No simulations here; only
#  the samples and a plot of four of them.
#
#  Run from the repository root (a new random set every run, or a fixed one with --seed):
#      julia --project=. exploratory/inclusions.jl
#      julia --project=. exploratory/inclusions.jl --seed 1234
#  Saves inclusions.png. Including this file defines the functions without plotting.
# =============================================================================
#
#  Rules for a sample, so that it fits the multiblock model of forward2d.jl, where
#  every lattice block is one block and inclusion i has the piece 𝒜_i = k0 Σ_{b ∈ D_i} G_b:
#    - every inclusion is at least `margin` blocks from the walls (the heaters
#      are on the top wall);
#    - inclusions are at least `gap` blocks apart, so they never touch and the
#      pieces stay separate;
#    - rectangles have sides of 1 to `max_size` blocks; an L-shape is a rectangle
#      of at least 2 × 2 blocks with a smaller rectangle cut from one corner
#      (non-convex, but still a union of blocks, so the model stays affine); a
#      disk is every block whose centre lies within a circle of radius 1.5 to
#      `max_size`/2 blocks, centred on a block centre or corner (a staircase
#      approximation of a circle, from 2 × 2 to about max_size × max_size blocks);
#    - k_i/k0 is log-uniform in [k_min, k_max].
# =============================================================================

using Printf
using Random

"""
    random_sample(rng; n = 16, q = 3, margin = 1, gap = 1, max_size = 5, p_L = 0.3,
                  p_disk = 0.3, k_min = 0.2, k_max = 5.0)

One random sample: `(; n, inclusions)` with each inclusion `(; cells, shape, k)`:
the lattice blocks (i, j) it covers (i along x, j along y, from 1 to n), `:rect`,
`:L` or `:disk`, and k/k0. The shapes are drawn with probabilities
1 - p_L - p_disk, p_L and p_disk.
"""
function random_sample(rng; n = 16, q = 3, margin = 1, gap = 1, max_size = 5, p_L = 0.3,
                       p_disk = 0.3, k_min = 0.2, k_max = 5.0)
    lo, hi = margin + 1, n - margin                       # allowed block range
    function rect(w, h)                                   # a w × h rectangle at a random position
        hi - lo + 1 >= max(w, h) || return nothing
        i0, j0 = rand(rng, lo:(hi - w + 1)), rand(rng, lo:(hi - h + 1))
        return [(i, j) for i in i0:(i0 + w - 1), j in j0:(j0 + h - 1)]
    end
    function shape_cells(shape)
        if shape == :rect
            return rect(rand(rng, 1:max_size), rand(rng, 1:max_size))
        elseif shape == :disk
            # the blocks whose centres lie within a circle of radius ρ around (ci, cj)
            ρ = 1.5 + rand(rng) * (max_size / 2 - 1.5)
            ci, cj = rand(rng, lo:hi) + rand(rng, (0.0, 0.5)), rand(rng, lo:hi) + rand(rng, (0.0, 0.5))
            cells = [(i, j) for i in floor(Int, ci - ρ):ceil(Int, ci + ρ), j in floor(Int, cj - ρ):ceil(Int, cj + ρ)
                     if (i - ci)^2 + (j - cj)^2 <= ρ^2]
            return all(c -> lo <= c[1] <= hi && lo <= c[2] <= hi, cells) ? cells : nothing
        end
        # L: a w × h rectangle without a cw × ch corner, cw < w and ch < h
        w, h = rand(rng, 2:max_size), rand(rng, 2:max_size)
        cw, ch = rand(rng, 1:(w - 1)), rand(rng, 1:(h - 1))
        cells = rect(w, h)
        cells === nothing && return nothing
        i0, j0 = minimum(first.(cells)), minimum(last.(cells))
        corner_i = rand(rng, Bool) ? (i0:(i0 + cw - 1)) : ((i0 + w - cw):(i0 + w - 1))
        corner_j = rand(rng, Bool) ? (j0:(j0 + ch - 1)) : ((j0 + h - ch):(j0 + h - 1))
        return [c for c in cells if !(c[1] in corner_i && c[2] in corner_j)]
    end
    for _ in 1:100                                        # restart if the inclusions do not fit
        taken = falses(n, n)                              # blocks of an inclusion or its gap
        inclusions = []
        for _ in 1:1000
            u = rand(rng)
            shape = u < p_L ? :L : u < p_L + p_disk ? :disk : :rect
            cells = shape_cells(shape)
            (cells === nothing || any(taken[c...] for c in cells)) && continue
            for (i, j) in cells, di in -gap:gap, dj in -gap:gap
                checkbounds(Bool, taken, i + di, j + dj) && (taken[i + di, j + dj] = true)
            end
            k = exp(log(k_min) + rand(rng) * (log(k_max) - log(k_min)))
            push!(inclusions, (; cells = vec(cells), shape, k))
            length(inclusions) == q && return (; n, inclusions)
        end
    end
    error("could not place $q inclusions; try smaller ones or a larger lattice")
end

# k/k0 on the lattice, as a matrix over the blocks (i along x, j along y)
function lattice_k(sample)
    K = ones(sample.n, sample.n)
    for inc in sample.inclusions, (i, j) in inc.cells
        K[i, j] = inc.k
    end
    return K
end

function describe(sample, label)
    println(label)
    for (t, inc) in enumerate(sample.inclusions)
        is, js = first.(inc.cells), last.(inc.cells)
        @printf("   D%d: %-5s %2d blocks, x-blocks %2d–%-2d, y-blocks %2d–%-2d, k/k0 = %.3f\n", t, inc.shape,
                length(inc.cells), minimum(is), maximum(is), minimum(js), maximum(js), inc.k)
    end
end

# one sample: log10(k/k0) on the lattice (red: better conductor, blue: worse),
# the lattice lines and the heaters on the top wall
function plot_sample(sample, title; k_lim = 5.0, heater_x = (0.2, 0.4, 0.6, 0.8))
    n = sample.n
    centres = ((1:n) .- 0.5) ./ n
    p = heatmap(centres, centres, permutedims(log10.(lattice_k(sample))); color = :balance,
                clims = (-log10(k_lim), log10(k_lim)), aspect_ratio = :equal, xlims = (0, 1), ylims = (0, 1),
                framestyle = :box, xlabel = "x", ylabel = "y", title, colorbar_title = "log₁₀ k/k₀")
    vline!(p, (1:(n - 1)) ./ n, color = :gray85, lw = 0.5, label = "")
    hline!(p, (1:(n - 1)) ./ n, color = :gray85, lw = 0.5, label = "")
    for (t, inc) in enumerate(sample.inclusions)
        i, j = sum(first.(inc.cells)) / length(inc.cells), sum(last.(inc.cells)) / length(inc.cells)
        ink = abs(log10(inc.k)) > 0.35 ? :white : :black      # readable on dark and light fills
        annotate!(p, (i - 0.5) / n, (j - 0.5) / n, text(@sprintf("D%d\n%.2f", t, inc.k), 7, ink))
    end
    scatter!(p, collect(heater_x), fill(1.0, length(heater_x)), color = :black, markershape = :dtriangle,
             ms = 6, label = "")
    return p
end

if abspath(PROGRAM_FILE) == @__FILE__
    using Plots
    k = findfirst(==("--seed"), ARGS)
    seed = k === nothing ? rand(UInt32) : parse(UInt32, ARGS[k + 1])
    rng = Xoshiro(seed)
    samples = [random_sample(rng) for _ in 1:4]
    println("seed = $seed (rerun with --seed $seed for the same samples)")
    for (s, sample) in enumerate(samples)
        describe(sample, "sample $s")
    end
    fig = plot([plot_sample(sample, "sample $s") for (s, sample) in enumerate(samples)]..., layout = (2, 2),
               size = (1100, 1000), plot_title = "random inclusions on a 16 × 16 lattice (numbers: k/k₀; ▼: heaters)")
    savefig(fig, joinpath(@__DIR__, "inclusions.png"))
    println("Saved inclusions.png")
end
