# Heat_Inversion

Recover the thermal conductivities of three embedded targets in a 2D box from
frequency-domain (lock-in) data of four surface heaters, which also act as the sensors.
Two deterministic inversions solve the same problem:

- **`fom_inversion.jl`**: Gauss–Newton with the full-order model (FOM, 6561 unknowns).
- **`rom_inversion.jl`**: Gauss–Newton with a parametric Galerkin reduced-order model
  (ROM) built from FOM snapshots.

Both invert noise-free data from a finer "truth" discretization, so there is no inverse crime.

## Setup

Requires Julia 1.12. From this folder, install the packages once:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Run all commands from this folder. `-t auto` solves the five frequencies in parallel.

## 1. FOM inversion

```sh
julia -t auto --project=. fom_inversion.jl               # report and plot
julia -t auto --project=. fom_inversion.jl --recompute   # recompute the inversion first
```

- On the first run it solves the truth model once (about a minute) and saves the data to
  `results/truth_sharp_robin_top.jls`.
- It runs Gauss–Newton from two starts, the nominal values and k = k0 everywhere, and
  prints the iterations and the estimates.
- It saves the numbers to `results/fom_inversion.jls` and the plot to `fom_inversion.png`.
  Set `MAKE_PLOTS = false` in the script to skip the plot.
- Later runs reload the saved results if the settings are unchanged. The cache compares
  only the settings, not the code: after changing `forward2d.jl` or the inversion
  code, run with `--recompute` or delete the `.jls` files.

## 2. ROM inversion

```sh
julia -t auto --project=. rom_inversion.jl
```

- It needs the truth data, so on a fresh clone run `fom_inversion.jl` first.
- **Offline**, it makes 56 FOM solves (7 parameter points × 8 frequencies) and
  orthonormalises the snapshots by a QR into the basis U. From U it forms the small matrices
  Hᵢ = UᵀAᵢU and Br = UᵀL.
- **Online**, it runs Gauss–Newton with the ROM from the nominal values, then checks the
  ROM against one FOM solve at the estimate.
- It only prints results and writes no files. It takes about 25 s.

## Expected result

Both inversions give k/k0 = 4.9968, 0.4998, 3.0012 (true values 5, 0.5, 3). The remaining
error of at most 0.06 % is the FOM's discretization error relative to the truth model. The
ROM reproduces the FOM data at the estimate to about 1e-12.

## Files

| File | Content |
|---|---|
| `forward2d.jl` | Test problem, heaters, frequencies, SBP multiblock operator, forward solves |
| `sbp_operators.jl` | 1D SBP and Legendre–Gauss–Lobatto operators |
| `fom_inversion.jl` | FOM inversion |
| `rom_inversion.jl` | ROM inversion |
| `results/` | Cached truth data and results (`.jls`, Julia's `Serialization` format, not in git) |
| `Project.toml` | Julia environment |
