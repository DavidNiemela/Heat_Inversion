# Heat_Inversion

Code for the report *Bayesian thermal inversion with a parametric reduced-order model and
Gauss–Radau error estimates* (D. Niemelä, J. Sefo, 2026).

**The problem.** Recover the thermal conductivities of three embedded targets in a 2D box from
frequency-domain (lock-in) data. There are four heaters on the top surface, which are also the
sensors, and eight frequencies ω, log-spaced in [1, 10³].

**The method.**
- **FOM:** a summation-by-parts (SBP) discretization with 6561 unknowns.
- **ROM:** a parametric Galerkin reduced-order model built from FOM snapshots.
- **Error estimate:** η, from Gauss–Radau quadrature (block Lanczos). It needs no extra FOM solve.

**Three posteriors are compared:**
- **π₀** uses the FOM;
- **π₁** uses the ROM and ignores its error;
- **π₂** uses the ROM, with variance σ² + γ_ℓ η² for its error, and γ_ℓ either 1 or calibrated from FOM solves.

## Setup

Requires Julia 1.12 (the `Manifest.toml` pins the package versions). Install the packages once,
from this folder:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

**How to run the scripts:**
- Run every script from this folder, as `julia -t auto --project=. <script>.jl`. `-t auto` solves the frequencies in parallel on threads.
- The timings in the report are from a 32-thread workstation. One FOM evaluation (eight frequencies) takes 0.24 s there.

## Reproducing the report

Run the scripts in this order. Each saves its numbers in `results/` (Julia `Serialization` format, not in git) and a preview figure (`.png`) in this folder.

| # | Command | Report |
|---|---|---|
| 1 | `fom_inversion.jl` | Truth data from a finer model (`results/truth_sharp_robin_top.jls`, about a minute, once); noise-free FOM inversion (Section 3.6, step 1; Table 1) |
| 2 | `mcmc_inversion.jl` | Noisy data (seed 512, ε = 10⁻³), greedy ROM (τ = 0.6, n = 116), FOM chain π₀ (1000 steps) (Section 3.6, steps 2–3; Table 1) |
| 3 | `rom_tolerance.jl` | Accuracy and cost of the ROM against its size; effectivity of η (Sections 4.2–4.3) |
| 4 | `rom_tolerance_posterior.jl` | π₁ against π₀ as the ROM tolerance decreases (Section 4.4) |
| 5 | `rom_l1l2.jl` | π₁, π₂ with γ = 1 and π₂ with calibrated γ_ℓ, for five ROMs (Section 4.5) |
| 6 | `NOISE_SEEDS=513:521 L1L2_ROMS=greedy:0.1 julia -t auto --project=. rom_l1l2.jl`, then `noise_coverage.jl` | Coverage over ten noise draws (Section 3.6, step 4) |
| 7 | `rom_calibration.jl` | Calibration of γ_ℓ: number of points, sampling region, against enriching the ROM (Section 4.6) |
| 8 | `export_figdata.jl` | Writes the pgfplots tables of the Section 4 figures to `figdata/` (reads the results of steps 2–5 and 7, recomputes nothing) |
| 9 | `heat_snapshots.jl` | Fig. 1: FOM temperature snapshots at three frequencies and three columns of the cross-ROM basis (`figdata/snap_fields.dat`) |

**Notes on the order:**
- **Step 2 must use its default settings, and must run before steps 4–7.** These scripts take the data, the truth and the reference posterior π₀ from the most recently computed run in `results/mcmc_inversion.jls` (`far_setup` in `rom_far.jl`). If you run `mcmc_inversion.jl` with other settings in between, run it again with the defaults and `--recompute`.
- **Step 6 needs step 5 first.**
  - The coverage uses seed 512 from step 5 and seeds 513–521 from step 6, which go to `results/seeds/`.
  - Run step 6 exactly as shown. Including seed 512 or other ROMs would overwrite the results of step 5.
  - For seeds other than 512 there is no FOM chain. Their reference is the FOM Laplace approximation.
- **The figures of the report** are pgfplots files in the report's LaTeX sources. They read the tables of steps 8 and 9, copied to the report's `figures/data/` folder.

**Settings.** Chain lengths and the ROMs compared can be changed through environment variables, listed in the header of each script (e.g. `L1L2_N`, `CAL_N`, `TOLPOST_TOLS`).

**Caching.**
- Later runs reload the saved results if the settings are unchanged. The cache compares only the settings, not the code.
- After changing `forward2d.jl`, `rom.jl` or a script, run it with `--recompute` (where supported) or delete the `.jls` file.

**Expected result of step 1.** Both inversions give k/k0 = 4.9968, 0.4998, 3.0012 (true values 5, 0.5, 3).
- The remaining error of at most 0.06 % is the FOM's discretization error relative to the finer truth model. So there is no inverse crime.
- `rom_inversion.jl` (optional, writes no files, about 25 s) repeats the deterministic inversion with a ROM built from 56 FOM solves, and reproduces the FOM data at the estimate to about 10⁻¹².

## Files

| File | Content |
|---|---|
| `forward2d.jl` | Test problem, heaters, frequencies, SBP multiblock operator, forward solves |
| `sbp_operators.jl` | 1D SBP and Legendre–Gauss–Lobatto operators |
| `rom.jl` | Parametric Galerkin ROM, Gauss–Radau error estimate η, greedy construction |
| `rom_far.jl` | Shared setup of the Section 4 scripts: data set and π₀ (`far_setup`), cross ROM, MAP, sampler, calibration of γ_ℓ |
| `fom_inversion.jl`, `rom_inversion.jl` | Deterministic inversions with the FOM and the ROM |
| `mcmc_inversion.jl`, `rom_tolerance*.jl`, `rom_l1l2.jl`, `rom_calibration.jl`, `noise_coverage.jl` | The experiments of the report (table above) |
| `export_figdata.jl`, `heat_snapshots.jl` | Data of the report's figures |
| `docs/sbp_heat_equation.md` | From the SBP formulation of the heat equation to the solution formula |
| `exploratory/` | Earlier exploratory scripts, not needed for the report and not maintained (see its README) |
| `open_boundary/` | Supplementary study, not in the report (below) |
| `results/`, `figdata/` | Outputs of the scripts (not in git) |

## Supplementary: `open_boundary/`

A separate study, not used in the report. It asks whether the looseness of η comes from the bounded domain or from the type of ROM basis.

**What it does:**
- It pushes the three walls without heaters to "infinity", by geometrically growing grid steps beyond the walls (`open_boundary.jl`).
- It compares η and the true error on the bounded and the open model (`plot_summary.jl`).
- It compares a polynomial block Lanczos basis against the snapshot basis (`lanczos_test.jl`, `plot_summary_lanczos.jl`).

**How to run it:**
- The scripts run from inside the folder: `cd open_boundary && julia -t auto --project=.. open_boundary.jl`.
- They write to `open_boundary/results/` and to PNGs in that folder.
- The header of each script describes its options (`OB_SCHEME`, `LZ_MODELS`, …).

## License

MIT, see `LICENSE`.
