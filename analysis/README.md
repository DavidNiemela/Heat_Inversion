# Analysis of the ROM error and its estimate

These scripts take a closer look at when the Gauss–Radau estimate η follows the true ROM error, and when it doesn't. **Two of the report's figures come from here** (closed box only):
- **Fig. 4 (§4.3):** the error and η at the truth against frequency, for the cross ROMs (tol 3·10⁻², 10⁻³, 0) and the greedy ROM (τ = 0.1). It comes from `analysis_data.jl`, `analysis_tol3.jl` and `analysis_greedy.jl`.
- **Fig. 7 and Table 4 (§4.6):** π₂ with γ_ℓ calibrated at the training points or at 20 prior draws, for the tol 3·10⁻² ROMs trained close to and far from the truth. It comes from `analysis_l2.jl`.

The rest is data for a separate analysis note (`analysis.tex`, kept outside this repository). They look at:
- ROMs trained close to the truth and far from it;
- compressed and uncompressed ROMs;
- the closed box of the report and the open domain of [`../supplementary/open_boundary`](../supplementary/open_boundary).

## How to run

Run every script from the repository root:

```sh
julia -t auto --project=. analysis/<script>.jl OUTDIR
```

- `OUTDIR` is the folder that receives the pgfplots tables (`an_*.dat`, `an_*.tex`), i.e. the note's `figures/data/` folder.
- The scripts share the `results/` folder of the main pipeline. The closed-box data set and its FOM posterior come from the latest run of `mcmc_inversion.jl`, so steps 1–2 of the main README must run first.
- FOM solves are cached in `results/` and reused across the scripts.

**Run order:**
1. `analysis_data.jl`. It writes `results/analysis_data.jls`, which the later scripts read.
2. `analysis_maps.jl` and `analysis_pairs.jl`. They also write the FOM caches `results/rom_error_map[_open].jls` and `results/rom_error_pair[_open].jls`.
3. `analysis_tol3.jl`, `analysis_greedy.jl` and `analysis_l2.jl`.

`rom_error_pair.jl` and `rom_error_map.jl` stand alone. They draw their own figures (PNGs in this folder) and share the FOM caches of step 2.

## Scripts

| Script | Content |
|---|---|
| `analysis_data.jl` | ROM error and η at the truth over test frequencies ω ∈ [0.3, 3000], and the ROM posteriors (π₁ chains), for the 7-point cross ROM trained close to (around μ) and far from the truth, compressed (tol 10⁻³) and uncompressed, on both domains. Env `AN_N` sets the chain length. |
| `analysis_maps.jl` | The ROM error and η against θᵢ, and over (ω, θᵢ), one θᵢ at a time with the others at the truth |
| `analysis_pairs.jl` | The error and η for each source–receiver pair, and their average over the pairs, against ω |
| `analysis_tol3.jl` | The same views for the coarsely compressed cross ROMs (tol 3·10⁻², as in `rom_far.jl`) |
| `analysis_greedy.jl` | The same views for the greedy ROMs of the report (τ = 0.6 and 0.1) |
| `analysis_l2.jl` | π₂ posteriors with γ_ℓ calibrated at the training points or at prior draws, for the tol 3·10⁻² ROMs |
| `rom_error_pair.jl` | Figure: the error of every source–receiver pair along ω, for the cross ROM (tol 10⁻³ and 0). Env `PAIR_MODEL=open` switches to the open domain. |
| `rom_error_map.jl` | Figures: the error and η over (ω, θᵢ) for ROMs trained at larger or smaller conductivities, or at fewer frequencies. Env `MAP_MODEL=open` switches to the open domain. |

The header of each script describes its settings and outputs in full.
