# Learned subgrid closure v1

`turbulence.neural_mixed`, weights `neuralwrf/closures/weights/neural_mixed_v1.pt`, 1,540 parameters.

![Learned closure skill](figures/learned_closure_skill.png)

## What it does

Ten dimensionless inputs per cell (shares of strain, rotation, stratification and horizontal buoyancy gradient, their contrast with neighbouring cells, distance to the lids) go through a small network that returns four bounded coefficients: eddy viscosity, eddy diffusivity, and the strength of a tensor-diffusivity flux for momentum and for heat. `mixing.py` turns these into fluxes. The tensor coefficients may be negative, because at coarse resolution the closure must also offset the smoothing of the upwind scheme.

By construction, not by penalty: mass, momentum and heat are conserved; viscosity and diffusivity are never negative; the result is unchanged by reflection and by adding a constant wind.

## Training

- **Reference:** 100 m runs of this same solver with viscosity 75 m²/s, averaged to 400 m so that coarse mass fluxes satisfy the coarse continuity equation exactly.
- **Events:** 16 training, 6 validation, 17 test (one is the canonical Straka case), plus 8 colder than any training event and 8 warm thermals. Split by event, never by time.
- **Method:** gradients through the full solver, rollouts of 240 s, then 480 s, then 900 s. Weights and call interval chosen on validation only. Seed 2 is released because it had the best validation score.

Rollout length matters: in a pilot, 60 s rollouts gave no gain in validation (0.070 to 0.072), while moving to 240 s gave 0.061 and the full schedule 0.048 to 0.050.

## Results

Free-running for 15 min, closure called every 4 steps. "No closure" means the physical viscosity alone, which every run includes. Smagorinsky was tuned on the training events (Cs 0.1, Prandtl number 1). The score is the mean-square error of θ′, u and w, each scaled by its training-set variance. Change against no closure, with 95% bootstrap intervals over events:

| Events | Smagorinsky, tuned | Same fluxes, four fitted constants | Learned, mean of 3 seeds | Learned, released seed |
|---|---|---|---|---|
| Unseen, same ranges (17) | +0.5% [-1.0, 2.6] | -7.2% [-9.0, -5.6] | **-29.1% [-32.9, -26.0]** | -32.5% [-35.5, -30.2] |
| Colder than training (8) | -5.3% [-7.2, -2.7] | -5.1% [-7.1, -3.5] | -15.3% [-20.1, -10.6] | -18.9% [-22.7, -16.0] |
| Warm thermals (8) | +7.9% [6.3, 9.2] | +5.4% [0.8, 8.5] | -29.1% [-34.3, -24.5] | -29.3% [-34.6, -24.6] |

- All 17 unseen events improve with every seed. In plain units (released seed): θ′ error 0.230 to 0.198 K, u 0.60 to 0.49 m/s, w 0.68 to 0.54 m/s.
- **Unseen resolution:** at 200 m, without retraining, the score falls 32% [-35, -26] (called every step).
- **Stability:** one hour, four times the training horizon, on all 17 events: finite, mass conserved, kinetic energy slightly below the run without closure throughout.
- **Cost:** 12% more time than the baseline called at the same interval. By the measured convergence rate, the same score would need a grid of about 350 m, which costs about 1.5 times as much in 2-D. Called every step, the closure costs 1.44 times and is close to break-even.

- **Repeated from scratch:** a fourth network, trained through the desktop program with other seeds for both events and weights, scores -33.0% on 8 further unseen events (better on 8 of 8). The released network scores -32.5% on the same 8.

## Weaknesses

- **It makes some things worse.** In the canonical Straka case the coldest air is too cold: -11.4 K against -8.9 K in the reference and -10.7 K without closure. The front runs 0.09 km too far, against 0.03 km.
- The temperature advantage fades: by 15 min the released seed is level with no closure and the other two seeds are slightly worse. The lasting gain is in wind.
- With the held call, one of eight very cold events got worse with seed 0.
- Skill is measured against the same solver at higher resolution, not against observations. It shows a resolution error corrected, not better physics.
- Trained in dry 2-D slices. It runs in 3-D and moist cases, but its skill there is unknown.

`monitor.jsonl` logs `closure_out_of_range`, the share of cells with an input outside the training range. Per-input ranges miss unusual *combinations*, so zero does not prove the closure is within its envelope.
