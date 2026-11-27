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

### 2a. Non-greedy ROM
Plot η and the true error against n on a test set around the prior (as `rom_greedy.png`).
Pick two tolerances, one with η (and the true error) below the noise level and one above.
Run L1 and L2 for both and compare with L0.

- Expectation: η/σ ≪ 1 gives no difference between L1 and L2; above the noise, L2 widens the posterior.
- Caveat: η overestimates the true error (by a factor of 10 to 250), so choose the "above" ROM
  with the true error also above σ.

### 2b. Greedy ROM
Same comparison with ROMs built greedily, with τ below and above 1 (e.g. τ = 0.1 and τ = 3,
already built in `rom_effectivity.jl` and plotted in `rom_greedy.png`). τ fixes η/σ on the training set directly.

### Metrics for 2a and 2b
Mean offset and sd ratio against L0, z of the truth, 90 % coverage. Preferably over several
noise draws.
