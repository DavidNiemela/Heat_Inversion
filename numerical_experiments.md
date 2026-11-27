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

So far (`rom_effectivity.jls`), η does **not** get tighter as n grows. Both η and the error decrease,
but their ratio stays the same or grows. At high frequency (ω = 373, 1000), η/err ≈ 2.5–9 at every n.
At low frequency (ω = 1, 2.7), η/err grows from ≈ 10²–3·10² at n = 4 to 10⁴–5·10⁴.
The max-over-frequencies curves of `rom_greedy.png` hide this, because they compare η at ω = 1 with the
error at ω = 1000. Likely cause: the Radau node at a = 0 puts a pole of F̃₂ at s = 0, which dominates
η at small |s| (possible fix: a = a lower bound of the spectrum, already an option of `rom_estimate`).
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

First results (partial run): ROM error at the FOM MAP, MAP and mean offsets as Mahalanobis length in L0 sd.

| tol | n | err/σ | L1 MAP offset | L1 mean offset | covers truth | chain time |
|---|---|---|---|---|---|---|
| 1e-1 | 22 | 6.1 | 4.43 | 4.38 | n n y | 11 s |
| 3e-2 | 30 | 1.4 | 1.54 | 1.62 | y y y | 13 s |
| 1e-2 | 35 | 0.18 | 0.32 | 0.47 | y y y | 15 s |
| 1e-3 | 51 | 0.013 | 0.01 | 0.31 | y y y | 26 s |

40 000 FOM steps would take ≈ 10 000 s. The saved L0 chain has only 900 steps after burn-in, so
mean offsets of ≈ 0.3 are within its Monte Carlo error.

### Results of 1a/1b (first run)
1a, cross (7 points): mean error 7.4σ (tol 1e-1, n = 22) → 0.89σ (1e-2, n = 35) → 0.044σ (1e-3, n = 51)
→ 1.9e-3σ (1e-4, n = 73). The 27-point grid is nearly the same down to tol 1e-3.

1b: FOM evaluation 0.22 s (32 threads, frequencies in parallel), 0.42 s serial; ROM evaluation 0.3–2 ms for
n ≤ 91, i.e. a speed-up of 100–800. Offline work: 1.7 s (cross) or 7.8 s (grid), so the ROM pays for itself
after ≈ 8 (cross) or ≈ 35 (grid) evaluations. Greedy build: 17 s (τ = 0.6) and 32 s (τ = 0.1).
ROM timings for n ≳ 100 were distorted by the threaded BLAS and are being re-measured with one BLAS thread.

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

- Script for 2a and 2b: `rom_l1l2.jl` (env `L1L2_ROMS`, default `cross:3e-2,cross:1e-1,greedy:0.1,greedy:3`)
  → `rom_l1l2.png` (one row per ROM, 2D marginals, 90 % ellipses against L0)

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

### Metrics for 2a, 2b and 2c
Mean offset and sd ratio against L0, z of the truth, 90 % coverage. Preferably over several
noise draws.

### Caveat on the reference L0
The saved FOM chain is short (minimum ESS 84, Monte Carlo error of the mean ≈ 0.11 L0 sd); all
ROM chains, even with ROM error 0.01σ, are offset by ≈ −0.3 sd in θ₁ from it. For the report:
a longer FOM chain, or the FOM Laplace approximation as a noise-free reference.
