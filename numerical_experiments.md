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

### 2b. Greedy ROM
Same comparison with greedy ROMs at τ = 0.1 (η ≪ σ) and τ = 3 (η of a few σ, true error ≪ σ).
τ fixes η/σ on the training set directly. The ROM at τ = 3 tests the hypothesis directly: L1 is accurate,
so any deviation of L2 γ=1 comes from the overestimating η.

- Script for 2a and 2b: `rom_l1l2.jl` (env `L1L2_ROMS`, default `cross:3e-2,cross:1e-1,greedy:0.1,greedy:3`)
  → `rom_l1l2.png` (one row per ROM, 2D marginals, 90 % ellipses against L0)

### Metrics for 2a and 2b
Mean offset and sd ratio against L0, z of the truth, 90 % coverage. Preferably over several
noise draws.

### Caveat on the reference L0
The saved FOM chain is short (minimum ESS 84, Monte Carlo error of the mean ≈ 0.11 L0 sd); all
ROM chains, even with ROM error 0.01σ, are offset by ≈ −0.3 sd in θ₁ from it. For the report:
a longer FOM chain, or the FOM Laplace approximation as a noise-free reference.
