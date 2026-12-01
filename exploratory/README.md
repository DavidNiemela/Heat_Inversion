# Exploratory scripts

Scripts from the exploration that led to the report. **None of them is needed to reproduce the
report, and they are not maintained.** They are kept for reference: some of them answer questions
that the report mentions only in passing.

Run them from the repository root, e.g. `julia -t auto --project=. exploratory/rom_far_plot.jl`.
They use the core files of the top folder (`forward2d.jl`, `rom.jl`, `rom_far.jl`, …) and read
and write the same `results/` folder as the main scripts. Several of them need the results of the
main pipeline first: the truth data of `fom_inversion.jl` and the latest run of
`mcmc_inversion.jl`.

| Script | Content |
|---|---|
| `sbp_vs_fv_1d.jl`, `sbp_vs_fv_2d.jl` | Choice of the forward model: SBP-SAT against finite volumes in 1D and 2D (sharp and smooth targets, single block and multiblock) |
| `check_rom_basis.jl` | Inspects the ROM basis of `rom_inversion.jl`: size, W-orthonormality, whether the loads lie in its span |
| `rom_error_slices.jl` | ROM data error over the parameter space, as 2D slices at one frequency |
| `rom_effectivity.jl` | Convergence of the greedy ROM and effectivity of η on a test set (superseded by `rom_tolerance.jl`) |
| `mcmc_inversion0.jl` | Earlier variant of `mcmc_inversion.jl`, with the γ_ℓ calibration inside the MCMC script |
| `compare_posterior_sd.jl` | Posterior standard deviations of the L0, L1 and L2 chains saved by `mcmc_inversion.jl` |
| `plot_posterior_2d.jl` | 2D marginals of the chains saved by `mcmc_inversion.jl` |
| `rom_far_plot.jl`, `rom_far_plot_samples.jl` | Posteriors for a small ROM trained far from the posterior (the setup of `rom_far.jl`), and their 2D marginals |
| `rom_far_seeds.jl` | The same comparison repeated over chain seeds, to separate bias from Monte Carlo error |
| `rom_far_directions.jl` | Where the far-trained ROM posteriors move, relative to the truth, the prior mean and the training centre |
| `rom_far_offline.jl` | γ_ℓ calibrated once per ROM (around the training centre) against once per data set |
| `rom_far_greedy.jl` | Greedy ROM with its training set centred far from the posterior |
| `rom_sigma.jl` | A fixed ROM as the noise level shrinks (dropped from the report) |
| `plot_heaters.jl` | Plot of the domain, the targets and the heater loads |
| `inclusions.jl` | Random inclusion layouts on a block lattice (not used by the model) |
| `numerical_experiments.md` | Working outline and notes of the experiments of the report, with intermediate results |
