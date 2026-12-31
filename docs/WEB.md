# The website

A static website in `web/`. GitHub Pages only hands out its files; the model runs on the visitor's own computer. Settings and results are not uploaded, there are no accounts, cookies or analytics, and the check result is kept only in the visitor's browser.

## What a visitor goes through

1. The page opens with a recorded storm (1 km grid). Nothing is tested yet.
2. When they ask to run something, the check starts. The processor, and the graphics card if the browser offers one, must reproduce a stored 40-minute storm with rain. The processor must also reproduce a cold outflow that uses the neural network, and a short storm with every other process switched on. The first two answers come from the PyTorch model in double precision, the third from the C source in double precision. The largest allowed error is a small multiple of the rounding error in single precision.
3. Whatever passes is timed at several sizes. Speed, memory and the browser's limits decide which grids are offered, on which device, and how long each should take. Later runs correct the estimate.
4. They choose an experiment, in the Simple or the Technical view. For a place, their browser asks Open-Meteo for the air above it, only after they press the button; that sends the place and the day to that service. Without it, a typical storm day is used, or a pasted sounding. For **Your own weather files** they choose files on their computer; the page reads them where they are.
5. The run happens in a background worker: 3-D view, maps, wind chart, conservation checks, and the final state as a NetCDF file. A run can be saved and continued later. An unstable run starts again with half the time step, at most twice.

If the graphics card gives no answer for 60 seconds, or fails during a run, the page uses the processor.

## The parts

| File | What it does |
|---|---|
| `engine/core.c`, `core.wasm` | The model in C, compiled to WebAssembly (single precision, one thread, 128-bit SIMD) |
| `engine/gpu.js`, `gpuphysics.js` | The storm and the added physics (all but lightning) in WebGPU compute shaders |
| `engine/files.js`, `reader.js`, `vendor/h5wasm/` | Opens NetCDF files, finds the variables, and puts the air on the model grid |
| `engine/check.js`, `reference.*` | The answer key and the comparison |
| `engine/worker.js` | Check, timing and run loop, off the main thread |
| `plan.js` | Which grids to offer, and time estimates |
| `site.js`, `maps.js`, `view3d.js` | The page, the maps and NetCDF export, the 3-D view |
| `world.js`, `land.json` | Map, soundings, storm ingredients, files for WRF |
| `sw.js` | Keeps a copy so that the site works offline |

## The experiments

| Experiment | In the manner of | What it adds to the storm core |
|---|---|---|
| Splitting thunderstorm | WRF ideal case | Warm rain only. Can use the graphics card |
| Storm over a place | WRF with a real sounding | Latitude, rotation, open edges, sun, ground or sea, boundary layer, ice, real vertical profile |
| Hurricane | HWRF | Published starting vortex, sea fluxes, ocean mixed layer that cools when stirred, shear, storm motion |
| Lightning storm | WRF-ELEC | Charge from graupel meeting ice and snow, electric field, breakdown, flashes |
| Smoke and ozone | WRF-Chem | Smoke, NO, NO2, ozone, nitric acid, sunlight, wash-out, NO made by lightning |
| Cold outflow | | The learned turbulence closure |
| Your own weather files | WRF, HWRF, WRF-Chem real cases | Three-dimensional start and changing edges from files, rotation that varies with latitude, land and sea, free grid and time step |

In the Technical view the processes can be combined, for example lightning in a storm over a place.

`engine/physics.c` holds the added physics and names the source of each scheme. All transfers between kinds of water go through one function that moves mass, heat and charge together.

### What is simplified

- One vertical profile for the whole area, except with own files: no fronts and no changing weather outside. The base wind is taken to be in balance with the rotation.
- No mountains, also not with own files. The area is all land or all sea, except with own files.
- Single-moment ice with fixed size distributions, no hail class.
- Heat loss to space is a relaxation of at most 2 K a day, not a radiation scheme.
- One hurricane grid, no nest that follows the eye, no vortex relocation or data assimilation. The sea has no upwelling.
- Flashes stay inside the cloud, and there are no channels or ground strikes.
- Five chemical species. No organic compounds, so ozone cannot be produced as smog. Smoke does not shade the sun.
- Lightning runs on the processor only, because its electric field needs a solver for the whole area. These parts exist only on the website and in `neuralwrf web`, not in the PyTorch version.
- On 25 to 50 km grids the time step must be 3 to 5 times shorter than in WRF, because heavy rain on such a grid becomes unstable and there is no cumulus scheme.

## Your own files

| Kind | Needs |
|---|---|
| WRF, HWRF (ARW output), WRF-Chem: `wrfout`, `wrfinput` | PH, PHB, P, PB, T, QVAPOR, U, V, XLAT, XLONG; uses HGT, TSK, SST, LANDMASK, SINALPHA, COSALPHA if present. Any map projection |
| ERA5 and other pressure-level data on a regular grid | Temperature, u, v, geopotential (or height), specific or relative humidity. Optional, in the same or a second file: mean sea level pressure, sea surface and skin temperature, land-sea mask |
| Soundings | University of Wyoming text, WRF `input_sounding`, CSV with named columns |
| Runs saved here | The saved file, plus the weather files if it started from them |

NetCDF 3 and NetCDF-4, packed or not. GRIB must be converted. The first chosen time is the start; later times pull a rim of 4 to 8 cells at each edge towards the files, interpolated in time. The model levels are evenly spaced, and the ground is at height zero everywhere: under mountains in the files, air is filled in downwards.

`neuralwrf web FILES` opens the same page from the installed program and takes files by path, however large: it cuts out what is needed first. `neuralwrf web --help` lists the settings.

## Explanations

- **What pushed the storm:** warmth, vapour and the weight of water and ice, added up through the strongest updraft; and heat gained and lost by each process.
- **What mattered:** every combination of up to four changes is run on the coarsest grid, and the difference is shared out with Shapley values. They add up to the difference exactly.
- **The air before the storm:** CAPE, CIN, cloud base, shear, helicity and more, in words and in numbers.

## Measured (December 2026, two-core cloud machine, Chrome 159)

| Test | Result |
|---|---|
| C engine in double precision against PyTorch | Outflow about 1e-15; storm with rain below 1e-10 after 240 steps |
| WebAssembly on the check storm | Error 3.0e-4 (allowed 9.3e-3) |
| WebGPU on the check storm, imitated in software | Error 5.2e-4 (allowed 9.3e-3) |
| 2 km storm, 2 hours, processor | 77 s |
| Same storm at 4 km on both paths | Same peak updraft (25 m/s) and rain (55 mm) |

| Hurricane, DCMIP2016 vortex, 50 km grid, days 4 to 10 | 945 to 967 hPa, mean wind at 1 km 41 to 60 m/s, 50 to 100 km from the centre. Nine published models: 950 to 990 hPa, 25 to 55 m/s, about 100 km |
| Same at 25 km, days 3 to 4 | 925 to 931 hPa, 63 to 69 m/s. Two published models: 920 to 940 hPa, 50 to 60 m/s |
| Hurricane set-up of the website, 4 days | Reaches hurricane strength over a 29 °C sea; with 12 m/s of shear it does not develop |
| Water, charge, energy in phase changes | Conserved to rounding error in double precision |
| Electric field against an exact solution | Within 1% |
| NO, NO2 and ozone in sunlight | Within 0.1% of the photostationary balance |
| CAPE, shear, helicity, precipitable water against MetPy 1.7.1 | CAPE within 2%, the others within 3% |

| Stress tests, `tests/test_web_stress.py` | Table on the site under Evidence |
| Full physics in WebGPU (imitated in software) against the C code | One step from the same state: 1 part in 10,000 or better. Check cases: land 6e-5, sea 5.2e-3 (allowed 5e-2; the C code itself, 1.2e-3 and 1.7e-3) |
| Files with known air, 25 km grid | From WRF layout: wind within 0.3 m/s, pressure within 0.4 Pa. From 0.5° ERA5 layout: wind 0.06 m/s on average, at most 1.3 m/s near the ground |

**Not tested yet:** files from the real ERA5 archive or a real WRF run (the tests use files of the same layout made from a formula), the live weather service (only with a stand-in, because this work was done without access to it), a real graphics card, Firefox, Safari and real phones. The full physics has been checked against laws and benchmarks, not against observed storms. On a 4 km or 2 km grid the storm is too coarse for its details to be trusted.

## Changing it

```bash
python -m http.server -d web 8000        # then open http://localhost:8000
sh web/engine/build.sh                   # after changing core.c (pip install ziglang==0.17.1)
python scripts/make_web_assets.py        # after changing the physics or the network; the page refuses the full physics until this is done
node scripts/make_web_hero.mjs           # new recording for the top of the page
pytest tests/test_web_engine.py tests/test_web_physics.py tests/test_web_stress.py
```

After a change to the engine, raise `ENGINE` in `site.js`, so that visitors' computers are checked again, and the number in `CACHE` in `sw.js`.
