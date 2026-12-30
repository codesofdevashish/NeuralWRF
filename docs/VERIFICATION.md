# Verification evidence for v0.1

Machine: two CPU cores, no GPU, PyTorch 2.16. Raw numbers are in `results/`. **Nothing here has been run on a GPU or compared with a WRF run**; see the end.

![Dry core verification](figures/dry_core_verification.png)

## Density current (Straka et al. 1993), float32, viscosity 75 m²/s, 900 s

| | Published, 25 m | 50 m | 100 m | 200 m |
|---|---|---|---|---|
| Front position (km) | 15.53 | 15.47 | 15.54 | 15.69 |
| Minimum θ′ (K) | -9.77 | -9.77 | -9.69 | -11.23 |
| Maximum u (m/s) | 36.46 | 36.25 | 35.75 | 34.69 |
| Minimum u (m/s) | -15.19 | -15.26 | -15.35 | -14.77 |
| Maximum w (m/s) | 12.93 | 13.02 | 13.11 | 12.37 |
| Minimum w (m/s) | -15.95 | -15.97 | -15.69 | -14.69 |
| Relative change in dry mass | | -7e-11 | -4e-11 | +2e-11 |

The front is where θ′ at the lowest level crosses -1 K. Published values are as tabulated in the [supplement of a 2019 Meso-NH study](https://gmd.copernicus.org/articles/12/2607/2019/gmd-12-2607-2019-supplement.pdf); the original is [Straka et al. 1993](https://doi.org/10.1002/fld.1650170103).

## Gravity wave against the exact compressible solution, float64, 1800 s

Set-up of [Baldauf & Brdar 2013](https://doi.org/10.1002/qj.2105). The exact solution is computed independently in `analytic.py`. Relative root-mean-square error:

| Grid spacing | T′ default | w default | T′ damping off | w damping off |
|---|---|---|---|---|
| 2000 m | 26.9% | 47.1% | 28.7% | 44.8% |
| 1000 m | 7.9% | 20.7% | 7.9% | 11.0% |
| 500 m | 3.0% | 10.7% | 2.1% | 2.9% |
| Order, last two | 1.41 | 0.95 | 1.92 | 1.92 |

The scheme is second order. WRF's default acoustic off-centring (0.1) adds a first-order error that dominates w; switching off only the off-centring restores w to order 1.73. Off-centring stays on by default because it stabilises steep flows, but it costs accuracy for gravity waves.

A second, smaller effect: with a mean wind, forward-backward acoustic splitting leaves an error that is first order in the *sub-step* length. At fixed step it falls 5.1e-5, 2.2e-5, 0.9e-5 for 6, 12 and 24 sub-steps. Without mean wind the measured order in time is 2.0.

## Splitting supercell (DCMIP2016), float32, 2 h

![Splitting supercell](figures/splitting_supercell.png)

| | 2 km | 1 km | Published models at 0.5 km |
|---|---|---|---|
| Updraft separated by 60 min | yes | yes | yes, all models |
| Peak updraft (m/s) | 41.2 | 42.3 | about 30 to over 55 |
| Rain rate over the last 5 min (10⁵ kg/s) | 79 | 51 | about 50 to 200 |
| Distance between updrafts at 120 min (km) | 50 | 49 | |
| Relative change, water + rain | -1e-9 | -2e-8 | |
| Relative change, dry mass | +3e-11 | -5e-13 | |
| Relative change, total energy | -1.4e-4 | -1.6e-4 | |
| Smallest water mixing ratio (kg/kg) | -5e-12 | -3e-12 | |

Set-up and published ranges: [Zarzycki et al. 2019](https://doi.org/10.5194/gmd-12-879-2019). Differences from that set-up: a flat plane instead of a small sphere, coarser grids, and vapour capped at 14 g/kg near the surface (Weisman & Klemp 1982). So this shows the right behaviour and magnitude. It is not a like-for-like score. The northern and southern storms are exact mirror images, as they must be.

Total energy is not conserved because kinetic energy lost to viscosity is not returned as heat, and falling rain carries energy out.

## Test suite

Version 0.2 has 101 tests: 60 for the model, described here, and 41 for the desktop program (choice of PyTorch build, decisions on simulated computers, access control of the local server, stop and continue bit for bit, crash and out-of-memory reports).

The 60 model tests: stencil weights, order of accuracy, resting atmosphere on stretched levels, conservation, uniform-tracer preservation, inertial oscillation, 3-D against 2-D, x-y rotation, mirror symmetry, gradients against finite differences, moist buoyancy worked by hand, water and enthalpy closure, bitwise restart, configuration and contract failures, training.

The suite was itself tested by planting 13 bugs. It first caught 8, and tests were added for the gaps; it now catches 11. The two not caught: a restart clock error that the run loop corrects anyway, and a 10% error in the acoustic-step buoyancy, which leaves the scheme consistent and second order but raises time-stepping error by about 6%.

A defect found by the run monitor and fixed: vapour diffusion was applied after the positive-definite limiter and produced values of -4e-5 kg/kg near 11 km. Subgrid fluxes now pass through the limiter.

## Speed and memory

| | Cells | Time |
|---|---|---|
| Supercell, 2 km, 2 h | 256,000 | about 3 min projected on two cores (0.25 s per step); 6.4 to 7.3 min measured on one core beside other jobs |
| Supercell, 1 km, 2 h | 655,360 | 46 min on one core beside other jobs |

Inference memory, measured on CPU for the moist 3-D case, is about 0.6 kB per cell (716 MB for 1.3 million cells). By that figure 8 GB holds on the order of 10 million cells; GPU use still has to be measured.

## Desktop program

Checked on Linux with two processor cores and no graphics card: installation from the ZIP into an empty home folder, update, automatic test, runs, stop and continue, closing and reopening during a run, a full training (29 min, 26 predicted), and removal. The 3-D storm was run at the extremes of its sliders on the 4 km and 2 km grids; the highest Courant number is 1.16 against a limit of 1.6.

## Not verified

- **Windows, macOS and any graphics card.** The installer's choices and the planner were tested against simulated ones only.
- **3-D storms on 500 m and 250 m grids**, which the program offers on fast computers, have not been run to the end.

- **GPU execution.** The core and closures were traced with simulated CUDA tensors and no CPU/GPU mix-up was found, but no GPU has run them. Run `pytest` and `neuralwrf benchmark` on yours, then compare one run on both devices.
- **Comparison with WRF itself.** All references are published solutions.
- Terrain, map projections, open boundaries, real data, ice, radiation, boundary layer, surface: not implemented.
