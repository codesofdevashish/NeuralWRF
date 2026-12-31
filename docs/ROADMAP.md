# Gates and next steps

| Gate (specification 17.5) | Status | Open items |
|---|---|---|
| G0 software skeleton | Met | Desktop program added in v0.2; third-party plugin loading deferred until signing and isolation exist |
| G1 dry solver | Met on CPU | GPU run; independent review of the equations (P0 exit criterion) |
| G2 hybrid dry model | Met in 2-D | 3-D turbulence; stronger test of the temperature drift |
| G3 moist model | Started | Ice, boundary layer, radiation, surface fluxes; precipitation validation |
| G4 regional model | Not started | Terrain-following coordinate, map factors, open boundaries, ERA5/GFS ingestion |
| G5 to G6 | Not started | |

Since v0.4 the website carries simplified versions of several G3 and G4 items: ice, surface fluxes, boundary layer, sunlight, rotation, open edges, real soundings, an idealised hurricane with ocean coupling, lightning and basic air chemistry ([WEB.md](WEB.md)). They are in C, not yet in the PyTorch core, so they cannot be trained or run on a graphics card there. Since v0.5 it also starts from WRF and ERA5 files with changing boundaries, on any grid, and runs all but lightning on the graphics card. Terrain, stretched levels, nesting, a radiation scheme, a cumulus scheme and data assimilation are still missing, and are what separates this from WRF and from a forecast.

## Order of work

1. **Run on a GPU.** `pytest`, `neuralwrf benchmark configs/supercell_1km.yaml`, then a CPU/GPU difference check. This fixes the real grid budget for everything after.
2. **Idealised tropical cyclone** (no real data needed): f-plane (already in the core), bulk surface fluxes over fixed SST, a simple boundary-layer scheme and a relaxation to a tropical sounding. This is the shortest path to the flagship application and to rapid-intensification questions.
3. **Terrain-following coordinate and lateral relaxation zone**, verified on resting atmosphere over a mountain and linear mountain waves.
4. **ERA5 initial and boundary conditions** for a Bay of Bengal domain, first as a dry-adiabatic plus warm-rain hindcast.
5. **WRF comparison:** `em_grav2d_x`, `em_quarter_ss` and `em_tropical_cyclone` with matched settings.
6. **Second learned closure**, chosen where the physics is most uncertain for cyclones: high-wind surface exchange or boundary-layer flux.

## What a network can and cannot buy

Cost in 3-D grows with the fourth power of resolution. A closure that is worth a modest grid refinement therefore pays, but it does not remove the need to resolve the storm. A laptop GPU will suit idealised 3-D storms and small regional domains at kilometres of grid spacing. Comprehensive chemistry, ocean coupling or large ensembles at that spacing will not fit.

## Novelty

Differentiable non-hydrostatic cores with learned subgrid turbulence already exist: [LEX](https://doi.org/10.5194/gmd-19-1103-2026) (GMD, February 2026) trains one through the solver on a thermal bubble, and [TerraFlow](https://doi.org/10.5194/egusphere-2026-7116) (preprint, November 2026) runs on JAX and PyTorch on the sphere. [NeuralGCM](https://doi.org/10.1038/s41586-024-07744-y) does it globally. So "a differentiable regional core with a neural closure" is not a claim to build a paper on. These look more open, subject to a proper literature review:

- learned high-wind surface and boundary-layer fluxes trained through a cyclone-resolving solver, judged on intensification;
- learned closures judged on cost against plain grid refinement, with conservation guaranteed by structure;
- moist, conservative learned physics in a regional model with open boundaries.
