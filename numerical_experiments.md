# Numerical experiments

Errors are in units of the noise level σ_ℓ = ε max|F_true(s_ℓ)|, ε = 10⁻³.
L0 = FOM posterior, L1 = ROM posterior with variance σ², L2 = ROM posterior with variance σ² + γ_ℓ η².

## 1. ROM accuracy, cost, and posterior (non-greedy ROM)

### 1a. Data error against ROM size
Non-greedy ROM: snapshots at fixed training points around the prior mean μ, compressed by
pivoted QR with tolerance `tol`. For decreasing `tol` (increasing basis size n), compare the
FOM and ROM data, ‖F(s_ℓ) − F₁(s_ℓ)‖₂ / σ_ℓ, averaged (and worst case) over a test set of
100 prior draws. Two training sets: the 7-point cross μ ± 0.3 eᵢ and the 27-point grid
μ + 0.3{−1,0,1}³. The two sets separate the effect of the tolerance from the reach of the training set.
η is shown for reference.

- Script: `rom_tolerance.jl` → `rom_tolerance.png` (panels a, b)

**Behaviour of η.** Track the effectivity η / ‖F − F₁‖ per frequency (median over the test set):

- against the basis size n: along the greedy (recorded at every step) and along the `tol` sweep;
- against the frequency ω, for a few ROMs; plot η and the true error against ω.

**Result:** η does **not** get tighter as n grows. Both η and the error decrease, but their ratio stays
the same or grows:

- At high frequency (ω = 373, 1000), η/err is 2–40 for every ROM.
- At ω = 1 it grows with n: along the greedy from ≈ 300 (n = 4) to 2–5·10⁴ (n ≳ 45); for the cross ROM
  from 10³ (n = 22) to 1.5·10⁴ (n = 141) and 5·10⁴ (n = 452).
- Across frequency, the ratio falls by 3–4 decades from ω = 1 to ω = 1000, for every ROM.
- η stays above the true error everywhere, except for the uncompressed grid ROM (n = 1732), where the
  error is at the level of rounding.

The max-over-frequencies curves of `rom_greedy.png` hide this, because for 20 ≤ n ≤ 85 they compare η at
ω = 1 with the error at ω = 1000.

**Not the Radau node** (tested earlier, `eta_radau.jl` in the scratchpad): with a = lower bound of the spectrum
(λ_min ≈ 3.4) instead of a = 0, the median η/err is unchanged (11 → 11 at n = 16, 456 → 454 at n = 105)
and only the worst case halves. Interpretation (not proved): the basis is a rational Krylov space
(shift-and-invert snapshots), so F₁ converges fast, while the Radau extension adds one polynomial block.
η measures the convergence of a polynomial approximation of 1/(λ + iω) on a wide spectrum, which is
slowest for small ω.
Consequence: γ_ℓ ≈ (err/η)² depends on the frequency and on n, so it must be calibrated per ROM.

- Script: `rom_tolerance.jl` → `rom_tolerance_eta.png` (a: greedy, b: tol sweep, effectivity against n
  per frequency; c: effectivity against ω; d: η and error against ω)

### 1b. Computational cost, FOM against ROM
Wall-clock time of one FOM evaluation (8 frequencies × 4 loads) and of one ROM evaluation
(F₁ only, as in L1; F₁ and η, as in L2), against n. Offline work counted fairly:

- non-greedy: snapshot solves + compression;
- greedy: FOM solves + η scans over the training set Ξ.

Report the speed-up t_FOM / t_ROM and the break-even number of evaluations
offline / (t_FOM − t_ROM). Also list L2's calibration cost (100 FOM evaluations per data set).

- Script: `rom_tolerance.jl` → table, `rom_tolerance.png` (panel c)

### 1c. FOM against ROM posterior
For the cheap cross ROM (7 FOM evaluations, no knowledge of the truth) at decreasing `tol`:
L1 MAP and L1 MCMC chain against the FOM posterior L0 (same data, noise, prior):

- offset of the mean (in L0 sd and Mahalanobis length);
- sd ratio;
- z of the truth;
- 90 % coverage;
- wall-clock time of the chain against the same number of FOM evaluations.

Expected result: once the ROM space is good enough, L1 reproduces L0 at a small fraction of the cost,
even though the ROM is cheaply built.

- Script: `rom_tolerance_posterior.jl` → `rom_tolerance_posterior.png`
- Tolerances 1e-1 … 1e-4 (not 0: n ≈ 450, one ROM evaluation then costs about as much as a FOM evaluation).

**Result.** ROM error and η at the FOM MAP (largest over ℓ), MAP and mean offsets as Mahalanobis length
in the L0 covariance.

| tol | n | err/σ | η/σ | L1 MAP offset | L1 mean offset | sd ratio | covers truth | chain time |
|---|---|---|---|---|---|---|---|---|
| 1e-1 | 22 | 6.1 | 3.0e3 | 4.43 | 4.38 | 0.95 0.95 0.83 | n n y | 5 s |
| 3e-2 | 30 | 1.4 | 1.7e3 | 1.54 | 1.62 | 0.91 1.02 0.87 | y y y | 8 s |
| 1e-2 | 35 | 0.18 | 1.1e3 | 0.32 | 0.47 | 0.97 1.14 0.91 | y y y | 10 s |
| 1e-3 | 51 | 0.013 | 50 | 0.01 | 0.31 | 0.97 1.14 1.04 | y y y | 22 s |
| 1e-4 | 73 | 1.3e-4 | 0.80 | 0.00 | 0.31 | 0.99 1.14 1.03 | y y y | 40 s |

- 40 000 FOM steps would take ≈ 8 800 s.
- The L1 chains of the accurate ROMs agree with each other to ±0.02 sd. Their common offset of 0.31 from
  L0 is the Monte Carlo error of the 900-step L0 chain.
- η at the MAP is 50σ for tol 1e-3, whose true error is 0.013σ: judged by η, this adequate ROM would be rejected.

### Results of 1a/1b
**1a**, mean over the test set of the largest error over ℓ:

- cross (7 points): 7.4σ (tol 1e-1, n = 22) → 0.89σ (1e-2, n = 35) → 0.044σ (1e-3, n = 51)
  → 1.9e-3σ (1e-4, n = 73) → 8e-6σ (1e-6, n = 141); the worst test point is 3–10× the mean;
- grid (27 points): no better down to tol 1e-3. The truncation, not the number of training points,
  sets the accuracy over the prior;
- greedy: 0.017σ (τ = 0.6, n = 116), 6e-4σ (τ = 0.1, n = 140); smallest gap between mean and worst.

**1b:**

- one FOM evaluation takes 0.24 s with the frequencies in parallel (32 threads), 0.45 s serial;
- one ROM evaluation (one BLAS thread) takes 0.09 ms (n = 22) to 3.5 ms (n = 141) for F₁, about twice that
  with η, a speed-up of 70–2500;
- uncompressed (tol 0, n = 452), one ROM evaluation takes 0.25 s, as much as the FOM;
- offline: cross 1.9 s, grid 8.4 s, greedy 17.5 s (τ = 0.6, 14 solves) and 33 s (τ = 0.1, 17 solves).
  These pay off after ≈ 8, 36, 75 and 144 evaluations.

## 2. L1 against L2

Three posteriors per ROM:

- **L1**: variance σ_ℓ²;
- **L2 γ=1** (uncalibrated): variance σ_ℓ² + η_ℓ(θ)², η taken at face value;
- **L2 cal**: variance σ_ℓ² + γ_ℓ η_ℓ(θ)², with γ_ℓ = mean|F − F₁|² / mean η² on 100 FOM
  evaluations at L1's MAP ± 3 Laplace sd (per data set).

Hypothesis: when η is of the order of the noise level or above, uncalibrated L2 performs
*worse* than L1, because η overestimates the true error (by a factor of 10 to 250):

1. *widening*: where η is large, the data are discounted although the ROM is accurate;
2. *bias*: the variance depends on θ, and the normalising term Σ log(π v_ℓ(θ)) penalises θ where η
   is large, pushing samples toward the training snapshots, independently of the data.

When η ≪ σ, L1 = L2. Calibrating γ_ℓ should remove the penalty where the ROM is accurate (L2 cal ≈ L1)
and widen the posterior where it is not (L2 cal better than L1).

Evidence so far (`rom_far_offline.jl`, `rom_far_seeds.jl`, 7-point cross ROM):

- ROM centred at the truth, L1 fine (offsets ≈ −0.6 sd, 4/4 coverage): L2 with γ = ½ has
  θ₁ offset −12.8 sd, θ₃ sd ratio 0.26, coverage 0/4. That is worse than L1, and narrower rather than wider.
- ROM trained 0.6 away, L1 biased (θ₃ −5.9 sd, coverage 0/8): L2 cal has θ₃ −1.0 sd and
  coverage 8/8. Here L2 cal is better than L1.
- Greedy ROM (n = 116, error ≈ 0.01σ): calibrated γ_ℓ ≤ 5e-3, so L2 cal = L1
  (`rom_far_plot_greedy.png`).

### 2a. Non-greedy ROM
Plot η and the true error against n on a test set around the prior (from 1a).
Pick two tolerances of the cross ROM around μ: one with the true error below σ and one above.
Run L1, L2 γ=1 and L2 cal for both and compare with L0.

- Caveat: η overestimates the true error, so choose the "above" ROM with the true error also above σ.
- Chosen from 1a (cross around μ; mean over test set of the largest over ℓ):
  tol 3e-2 (n = 30, err 3.7σ, η 3300σ: both above),
  tol 1e-3 (n = 51, err 0.04σ, η 240σ: η above, error below; tests the hypothesis),
  tol 1e-6 (n = 141, err 1e-5σ, η 0.16σ: both below).

### 2b. Greedy ROM
Same comparison with greedy ROMs at τ = 0.1 (η ≪ σ) and τ = 3 (η of a few σ, true error ≪ σ).
τ fixes η/σ on the training set directly. The ROM at τ = 3 tests the hypothesis directly: L1 is accurate,
so any deviation of L2 γ=1 comes from the overestimating η.

- Script for 2a and 2b: `rom_l1l2.jl` (env `L1L2_ROMS`, default
  `cross:3e-2,cross:1e-3,cross:1e-6,greedy:0.1,greedy:3`)
  → `rom_l1l2.png` (one row per ROM, 2D marginals, 90 % ellipses against L0)

### Results of 2a/2b
Each cell gives the largest offset of a component of the mean (in L0 sd), with the truth coverage
(components of 3) in brackets. err and η are at the FOM MAP.

| ROM | n | err/σ | η/σ | L1 | L2 γ=1 | L2 cal |
|---|---|---|---|---|---|---|
| cross 3e-2 | 30 | 1.4 | 1.7e3 | 0.99 (3/3) | **19.7 (1/3)** | 1.08 (3/3) |
| cross 1e-3 | 51 | 0.013 | 50 | 0.31 (3/3) | **3.02 (0/3), z = +13** | 0.33 (3/3) |
| cross 1e-6 | 141 | 1e-7 | 2e-3 | 0.30 (3/3) | 0.33 (3/3) | 0.34 (3/3) |
| greedy τ = 3 | 108 | 0.020 | 0.45 | 0.30 (3/3) | 0.31 (3/3) | 0.33 (3/3) |
| greedy τ = 0.1 | 140 | 6e-4 | 0.014 | 0.30 (3/3) | 0.33 (3/3) | 0.34 (3/3) |

- The hypothesis holds: uncalibrated L2 is much worse than L1 once η > σ, even for an accurate ROM (cross 1e-3).
- L2 with γ = 1 is **narrower** than L0 (θ₃ sd ratio 0.28 and 0.15): the log v penalty (bias mechanism) dominates.
- The calibrated γ_ℓ range from 1e-11 (ω = 1) to 1e-3–1e-2 (high ω), close to (err/η)². Calibrated L2 = L1
  for all five ROMs: harmless, but no improvement, because no L1 here is biased by more than ≈ 1 sd.

### 2c. Cost and sampling region of the calibration
Per data set, the calibration costs M FOM evaluations = 8M single-frequency solves (M = 100: ≈ 22 s).
That is ≈ 200× cheaper than FOM MCMC (20 000 steps ≈ 73 min), but more FOM work than building the
ROM (cross: 56 solves; greedy: 14 solves).

The effectivity err/η is not constant in θ: it is small near the training snapshots and grows away from them.
γ_ℓ must therefore be measured where the L2 posterior lives. Observed so far: offline calibration around the
training centre gives γ ≈ 100× too small (L2 ≈ L1); L1's MAP ± 3 Laplace sd works;
re-calibrating on L2 draws changes γ by up to 2.8× for the small ROM.

Study on the cross ROM trained 0.6 away (L1 clearly biased), against L0:

- *region* (M = 100): offline around the training centre; L1 MAP + k·Laplace with k = 1, 3, 8;
  two-stage (re-calibrated on L2 draws, cost 2M);
- *number of points*: k = 3 with M = 5, 10, 20, 50 (3 random subsets each);
- *selected frequencies*: FOM solves only where η_ℓ(θ_MAP) ≥ 0.1σ_ℓ (γ only matters where γη² ≳ σ²);
- *baseline*: the same M FOM evaluations used as snapshots instead (ROM enriched with the
  calibration points, then L1). This is the fair competitor of calibrated L2.

Possible follow-up without per-device FOM solves: fit err ≈ a_ℓ η^{b_ℓ} offline over a broad region
(e.g. on the `rom_effectivity.jls` scatter data); b ≠ 1 would explain why a constant ratio fitted at the
training centre fails.

- Script: `rom_calibration.jl` → `rom_calibration.png` (offset and largest |z| against FOM solves spent)

### Results of 2c
L1 without calibration: ‖Δ‖_Σ = 11.6, misses the truth in θ₁ and θ₃. Solves = FOM single-frequency solves.

| variant | solves | ‖Δ‖_Σ | covers |
|---|---|---|---|
| L2, offline (around training centre) | 800 | 8.9 | n y n |
| L2, k = 1 | 800 | 6.4 | y y y |
| L2, k = 3 | 800 | 4.8 | y y y |
| L2, k = 8 | 800 | 2.6 | y y n |
| L2, two-stage (L2 draws) | 1600 | 8.1 | y y y |
| L2, k = 3, M = 5 / 10 / 20 / 50 | 40–400 | 4.6–6.2 / 2.7–6.8 / 4.8–5.5 / 4.6–4.8 | y y y |
| L2, k = 3, frequencies with η ≥ 0.1σ (7 of 8) | 700 | 4.8 | y y y |
| L1, enriched with 5 / 20 / 100 points, tol 3e-2 (n = 30) | 40–800 | 2.3–2.5 | y n y |
| L1, enriched with 5 / 20 / 100 points, tol 1e-3 (n = 55) | 40–800 | **0.30–0.34** | y y y |

- **Region:** offline calibration gives γ 100× too small at ω = 373. A wider region gives a larger γ and less bias.
  The two-stage scheme covers about the region of k = 1 and does not help.
- **No calibration removes the bias.** Calibrated L2 restores coverage by widening (sd ratio 1.7–2.4).
- **M ≈ 20** (160 solves, ≈ 4 s) is enough; M = 5 already gives γ within a factor ≈ 2.
- **Control (no enrichment), far cross ROM at decreasing tol:**

  | tol | n | err/σ at FOM MAP | MAP offset |
  |---|---|---|---|
  | 3e-2 | 29 | 4.3 | 12.05 |
  | 1e-2 | 33 | 1.0 | 2.67 |
  | 1e-3 | 51 | 0.043 | 0.05 |
  | 1e-4 | 70 | 1.3e-3 | 0.00 |

  The far-from-training bias comes from the **truncation** (tol 3e-2), not from the distance.
  The enrichment result at tol 1e-3 mostly reflects the looser truncation.
- **Conclusion:** for this problem the calibrated error model is safe but rarely useful. It matters only for a
  deliberately truncated ROM, and then it restores coverage without removing the bias, at a cost
  (M ≈ 20 FOM evaluations per data set) that would buy a ROM accurate enough to make it unnecessary.
  Uncalibrated L2 is harmful as soon as η > σ.

## Report figures
`export_figdata.jl [OUTDIR]` writes the data of the report's Section 4 figures (pgfplots tables) from the
saved results; the Overleaf project reads them from `figures/data/`.

### Metrics for 2a, 2b and 2c
Mean offset and sd ratio against L0, z of the truth, 90 % coverage. Preferably over several
noise draws.

### Caveat on the reference L0
The saved FOM chain is short (900 steps after burn-in, minimum ESS 84, Monte Carlo error of the mean
≈ 0.11 L0 sd); all accurate ROM chains agree with each other but are offset by ≈ 0.3 (Mahalanobis) from it.
For the final report: a longer FOM chain, or the FOM Laplace approximation as a noise-free reference.
