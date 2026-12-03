# Heat_Inversion

[![Julia 1.12](https://img.shields.io/badge/Julia-1.12-9558B2?logo=julia)](https://julialang.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Code for the report *Bayesian thermal inversion with a parametric reduced-order model and
Gauss–Radau error estimates* by J. Sefo and D. Niemelä: the final project of the PhD course
Computational and Bayesian Inverse Problems (Linköping University, autumn 2026).

<p align="center"><img src="docs/setup.png" alt="The test problem: a box with three targets and four heaters on the top wall" width="480"></p>

**The problem.** Three rectangular targets are hidden in a 2D box. Four heaters on the top surface
are also the sensors. Each heater is modulated at eight frequencies ω, log-spaced in [1, 10³], and
each sensor records the lock-in response, which gives 80 complex data. From these noisy data, we
recover the targets' conductivities k/k₀ (true values 5, 0.5 and 3) with Bayesian inference.

**The method:**
- **FOM:** a summation-by-parts (SBP) discretization with 6561 unknowns.
- **ROM:** a parametric Galerkin reduced-order model built from FOM snapshots.
- **Error estimate:** η, from Gauss–Radau quadrature (block Lanczos). It needs no extra FOM solve.

Three posteriors are compared:
- **π₀** uses the FOM;
- **π₁** uses the ROM and ignores its error;
- **π₂** uses the ROM with variance σ² + γ_ℓ η² for its error, with γ_ℓ either 1 or calibrated from FOM solves.

**Main results:**
- A ROM built from seven FOM evaluations reproduces the FOM posterior once its error is a fraction of the noise. A chain then takes seconds instead of hours.
- η bounds the error from above, but overestimates it by 10³–10⁴ at low frequencies.
  - Taken at face value (γ = 1), it biases π₂ and makes it overconfident.
  - Calibrated with 20 FOM evaluations at prior draws, it is harmless. For a coarse ROM it halves the bias and restores the coverage of the truth.
- A less truncated ROM removes the bias without extra FOM solves. For this problem, it is the better remedy.

## Quick start

You need Julia 1.12; `Manifest.toml` pins the package versions. From the repository root:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'   # once
julia -t 4 --project=. fom_inversion.jl                # truth data and FOM inversion
julia -t 4 --project=. mcmc_inversion.jl               # noisy data, greedy ROM, posteriors π₀, π₁, π₂
```

- `-t 4` solves the frequencies in parallel on 4 threads. Use `-t auto` on a workstation.
- **Expected result of `fom_inversion.jl`:** both inversions return k/k₀ = 4.9968, 0.4998, 3.0012.
  - The remaining error of at most 0.06 % is the FOM's discretization error, relative to a finer truth model. So there is no inverse crime.
  - The first run also writes the truth data, which takes about a minute.

## Reproducing the report

Run the scripts from the repository root, in this order. Each one saves its numbers in `results/`
and a preview figure (`.png`) in the root.

| # | Command | In the report |
|---|---|---|
| 1 | `fom_inversion.jl` | Truth data; noise-free FOM inversion (§3.6 (i), Table 1) |
| 2 | `mcmc_inversion.jl` | Noisy data (seed 512, ε = 10⁻³), greedy ROM (τ = 0.6), FOM chain π₀ (§3.6 (ii)–(iii), Table 1) |
| 3 | `rom_tolerance.jl` | Fig. 3: accuracy and cost of the ROM against its size; effectivity of η over the test set (§4.2–4.3) |
| 4 | `rom_tolerance_posterior.jl` | Fig. 5, Table 2: π₁ against π₀ as the ROM tolerance decreases (§4.4) |
| 5 | `rom_l1l2.jl` | Fig. 6, Table 3: π₁, π₂ with γ = 1 and π₂ with calibrated γ_ℓ, for five ROMs (§4.5) |
| 6 | `NOISE_SEEDS=513:521 L1L2_ROMS=greedy:0.1 julia -t auto --project=. rom_l1l2.jl`, then `noise_coverage.jl` | Coverage over ten noise draws (§3.6 (iv)) |
| 7 | `rom_calibration.jl` | §4.6: for the ROM trained far from the truth, the calibration around the π₁ MAP (row "L2, k = 3, M = 100", column Laplace: ‖Δ‖ ≈ 5.0), and the baseline of spending the FOM solves on extra snapshots (rows "enriched", M = 5) |
| 8 | `analysis/`: `analysis_data.jl`, then `analysis_maps.jl` and `analysis_pairs.jl`, then `analysis_tol3.jl` and `analysis_greedy.jl` | Fig. 4: the ROM error and η against frequency, for four ROMs (§4.3) |
| 9 | `analysis/analysis_l2.jl` (after `analysis_data.jl`) | Fig. 7, Table 4: γ_ℓ calibrated at the training points or at prior draws, close and far ROM (§4.6) |
| 10 | `export_figdata.jl` | The pgfplots tables of Figs. 3, 5 and 6, in `figdata/` (recomputes nothing) |
| 11 | `heat_snapshots.jl` | Figs. 1 and 2: FOM temperature snapshots and columns of the ROM basis (`figdata/snap_fields.dat`) |

**Steps 8 and 9:**
- Run them as `julia -t auto --project=. analysis/<script>.jl OUTDIR`.
- They write their pgfplots tables directly to `OUTDIR`; see [`analysis/README.md`](analysis/README.md).
- They also compute the open-domain results of a separate analysis note. The report uses only the closed box.

**The control in §4.6** (the far ROM with no extra FOM solves, at tol = 3·10⁻², 10⁻², 10⁻³ and 10⁻⁴) is the row at shift 0.6 of the sweep in `rom_far.jl`:

```sh
for tol in 3e-2 1e-2 1e-3 1e-4; do FAR_TOL=$tol ROM_FAR=sweep julia -t auto --project=. rom_far.jl; done
```

Most steps take minutes. The long ones on a 32-thread workstation are:
- `rom_l1l2.jl`: about 8 h;
- `rom_calibration.jl`: about 1.3 h;
- `rom_tolerance_posterior.jl`: about 20 min.

`rom_inversion.jl` is optional. It repeats the deterministic inversion with a ROM built from 56 FOM solves, writes no files and takes about 25 s.

<details>
<summary><b>Notes on the order, settings and caching</b></summary>

- **Step 2 must use its default settings, and must run before steps 4–9.** These scripts take the data, the truth and the reference posterior π₀ from the most recent run in `results/mcmc_inversion.jls` (`far_setup` in `rom_far.jl`). If you run `mcmc_inversion.jl` with other settings in between, run it again with the defaults and `--recompute`.
- **Step 6 needs step 5 first.**
  - The coverage uses seed 512 from step 5 and seeds 513–521 from step 6, which go to `results/seeds/`.
  - Run step 6 exactly as shown. Including seed 512 or other ROMs would overwrite the results of step 5.
  - For seeds other than 512 there is no FOM chain. Their reference is the FOM Laplace approximation.
- **The figures of the report** are pgfplots files in the report's LaTeX sources. They read the tables of steps 8–11.
- **Settings:** chain lengths and the ROMs compared can be changed through environment variables, which are listed in the header of each script (e.g. `L1L2_N`, `CAL_N`, `TOLPOST_TOLS`).
- **Caching:**
  - Later runs reload the saved results if the settings are unchanged. The cache compares only the settings, not the code.
  - After changing `forward2d.jl`, `rom.jl` or a script, run it with `--recompute` (where supported) or delete the `.jls` file.
- **Timings:** the timings in the report are from a 32-thread workstation. One FOM evaluation (eight frequencies) takes 0.24 s there.

</details>

## Repository layout

```
├── forward2d.jl          test problem, heaters, frequencies, SBP multiblock operator, forward solves
├── sbp_operators.jl      1D SBP and Legendre–Gauss–Lobatto operators
├── rom.jl                parametric Galerkin ROM, Gauss–Radau estimate η, greedy construction
├── rom_far.jl            shared setup of the Section 4 scripts (data set, π₀, MAP, sampler, calibration)
├── fom_inversion.jl … heat_snapshots.jl     the report pipeline (table above)
├── docs/                 derivation of the SBP heat equation; the figure above
├── analysis/             Figs. 4 and 7 (Table 4) of the report: the ROM error and η in detail
├── supplementary/        side studies: open boundary, inversion with two frequencies
├── exploratory/          earlier exploratory scripts (not maintained)
└── results/, figdata/    outputs of the scripts (not in git)
```

## Beyond the report

- **[`analysis/`](analysis):** besides Figs. 4 and 7, the scripts write the data of a separate analysis note. That covers the error and η against parameter and sensor pair, also on the open domain.
- **[`supplementary/`](supplementary):** two side studies.
  - Does a bounded domain make η loose? This one pushes the walls towards infinity.
  - How much do the eight frequencies matter? This one inverts with two of them.
- **[`exploratory/`](exploratory):** the scripts of the exploration that led to the report. They are kept for reference and not maintained.
- **[`docs/sbp_heat_equation.md`](docs/sbp_heat_equation.md):** from the SBP formulation of the heat equation to the solution formula.

## License

MIT, see [`LICENSE`](LICENSE).
