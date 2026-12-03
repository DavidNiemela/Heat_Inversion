# Supplementary studies

Two side studies that are **not part of the report**. Each folder is self-contained. Run its scripts from inside the folder with the project two levels up:

```sh
cd supplementary/<study>
julia -t 4 --project=../.. <script>.jl
```

The scripts write cached numbers to `results/` and figures (`.png`) to their own folder. Neither is in git.

## `open_boundary/`: does the bounded domain make η loose?

In the report, the Gauss–Radau estimate η overestimates the ROM error by orders of magnitude. This study asks whether that comes from the bounded box, and if not, from where.

- **The open model:** the three walls without heaters are pushed towards infinity by k grid steps that grow geometrically, h_j = h e^{jπ/√k}, with u = 0 at the far ends.
- **What it compares:** η and the true error on the bounded and the open model, a polynomial (block Lanczos) basis against the snapshot basis, and sweeps over ω and θ.
- **What it finds:**
  - The open domain alone does not make η tight.
  - η follows errors that come from missing frequencies to within a factor of about 2–20.
  - η overestimates errors that come from a change of θ, by up to 10³–10⁴ at low ω. That is the case the greedy and the MCMC evaluate.

| Script | Content |
|---|---|
| `open_boundary.jl` | The models (`fd_model`, `fv_model`) and the main comparison of bounded against open: error and effectivity η/error of cross and greedy ROMs. Env `OB_SCHEME`, `OB_K`, … in the header. The other scripts include it. |
| `check_open_boundary.jl` | How good an open boundary the geometric extension is, against a brute-force graded open domain |
| `plot_open_boundary.jl` | Pictures of the grid, of the temperature fields through the walls, and of the data difference against the reference |
| `plot_summary.jl` | One summary figure: step sizes, \|u\| through the left wall, and the effectivity on the three domains |
| `lanczos_test.jl` | Is the looseness caused by the type of basis? Block Lanczos (polynomial Krylov) against snapshot (rational) bases, at imaginary and real shifts |
| `plot_summary_lanczos.jl` | The summary figure with the block Lanczos basis (run `plot_summary.jl` first) |
| `extend_grid.jl` | Does a longer geometric extension (k = 6, 12, 24) make η tighter at low frequencies? |
| `omega_sweep.jl` | Error and η along a fine line of frequencies ω, for the compressed and the full cross ROM. Env `SW_MODEL=bounded` gives the closed box. |
| `theta_sweep.jl` | Error and η along a line in θ through the training points, at fixed data frequencies. Env `TS_MODEL=bounded` gives the closed box. |

## `two_frequencies/`: how much do the eight frequencies matter?

The report's data set has 8 frequencies × 10 independent entries = 80 complex data. `two_frequencies.jl` repeats the FOM inversion with the same noisy data, restricted to two frequencies.
- **Default frequencies:** the two middle ones, ω ≈ 19.3 and 51.8. `TF_FREQS=3,4` picks others.
- **Chain length:** `TF_N` sets it (default 2000, about 3 minutes).
- **Requirements:** the truth data of `fom_inversion.jl`. If present, it also uses the FOM chain of `mcmc_inversion.jl` as the 8-frequency reference.

**Result for ω = 19.3 and 51.8:**
- **Without noise,** the two frequencies identify all three targets. Gauss–Newton reaches k/k₀ = 4.997, 0.500, 3.001.
- **With noise (ε = 10⁻³),** the posterior standard deviations are 1.4×, 2.6× and 2.3× those with all eight frequencies (shallow, middle, deep target), and the 90 % intervals still contain the truth.
- **Which frequencies inform what:** the sensitivity of each single frequency shows that the low frequencies (ω ≤ 7) carry the information about the deep targets. Frequencies above ω ≈ 140 carry none.
