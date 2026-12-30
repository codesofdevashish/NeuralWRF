# The website

A static website in `web/`. GitHub Pages only hands out its files; the model runs on the visitor's own computer. Nothing is uploaded, there are no accounts, cookies or analytics, and the check result is kept only in the visitor's browser.

## What a visitor goes through

1. The page opens with a recorded storm (1 km grid). Nothing is tested yet.
2. When they ask to run something, the check starts. The processor, and the graphics card if the browser offers one, must reproduce a stored 40-minute storm with rain. The processor must also reproduce a cold outflow that uses the neural network. The answers come from the PyTorch model in double precision. The largest allowed error is twenty times the rounding error of PyTorch in single precision.
3. Whatever passes is timed at several sizes. Speed, memory and the browser's limits decide which grids are offered, on which device, and how long each should take. Later runs correct the estimate.
4. The run happens in a background worker: 3-D view, maps, wind chart, conservation checks, and the final state as a NetCDF file.

If the graphics card gives no answer for 60 seconds, or fails during a run, the page uses the processor.

## The parts

| File | What it does |
|---|---|
| `engine/core.c`, `core.wasm` | The model in C, compiled to WebAssembly (single precision, one thread, 128-bit SIMD) |
| `engine/gpu.js` | The storm in WebGPU compute shaders |
| `engine/check.js`, `reference.*` | The answer key and the comparison |
| `engine/worker.js` | Check, timing and run loop, off the main thread |
| `plan.js` | Which grids to offer, and time estimates |
| `site.js`, `maps.js`, `view3d.js` | The page, the maps and NetCDF export, the 3-D view |
| `sw.js` | Keeps a copy so that the site works offline |

## What is included

The same dynamics as the PyTorch model on uniform levels with periodic sides, constant-K mixing, Kessler warm rain, and the learned closure for the 2-D outflow. The Smagorinsky closure, rotation, the gravity-wave test, training and restarts are only in the full version. The graphics card is used for storms only: a 2-D outflow is faster on the processor.

## Measured (December 2026, two-core cloud machine, Chrome 159)

| Test | Result |
|---|---|
| C engine in double precision against PyTorch | Outflow about 1e-15; storm with rain below 1e-10 after 240 steps |
| WebAssembly on the check storm | Error 3.0e-4 (allowed 9.3e-3) |
| WebGPU on the check storm, imitated in software | Error 5.2e-4 (allowed 9.3e-3) |
| 2 km storm, 2 hours, processor | 77 s |
| Same storm at 4 km on both paths | Same peak updraft (25 m/s) and rain (55 mm) |

**Not tested yet:** a real graphics card, Firefox, Safari and real phones. On a 4 km or 2 km grid the storm is too coarse for its details to be trusted.

## Changing it

```bash
python -m http.server -d web 8000        # then open http://localhost:8000
sh web/engine/build.sh                   # after changing core.c (pip install ziglang==0.17.1)
python scripts/make_web_assets.py        # after changing the physics or the network
node scripts/make_web_hero.mjs           # new recording for the top of the page
pytest tests/test_web_engine.py
```

After a change to the engine, raise `ENGINE` in `site.js`, so that visitors' computers are checked again, and the number in `CACHE` in `sw.js`.
