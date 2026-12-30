# NeuralWRF

An atmospheric model you install like any other program. The first time it opens, it tests the computer: is each processor and graphics card *right*, how fast is it, how much memory is free. From those measurements it decides which features and which grids to offer, and how long each will take.

Under the interface is a differentiable, flux-form, non-hydrostatic model in PyTorch that solves the same class of equations as WRF-ARW, with physics that can be trained inside the solver.

There is also a [website version](docs/WEB.md): it checks the visitor's computer and runs the model there, inside the browser, with nothing to install. [How to publish it on GitHub](docs/PUBLISH.md). To use a free graphics card at Google, open `colab/NeuralWRF.ipynb` in Google Colab.

**Status: v0.3, research prototype.** It runs idealised experiments on a flat, periodic domain with warm rain. It cannot run a real-data forecast yet. It is independent code, not affiliated with WRF, and not a validated replacement for it.

## Install

Unpack the whole ZIP file, then:

| System | Do this |
|---|---|
| Windows 10 or 11 | Double-click **Install on Windows.bat**. If Windows shows "Windows protected your PC", choose More info, then Run anyway: the file is not signed. |
| macOS | Right-click **Install on Mac.command** and choose Open. If macOS refuses, open Terminal, type `sh ` followed by a space, drag `install.sh` into the window and press Enter. |
| Linux | `sh install.sh` |

It needs 64-bit Python 3.10 to 3.14 (3.13 is best; the Windows file offers to install it), an internet connection, and up to 12 GB of free disk space (about 3 GB on Windows and macOS without an NVIDIA card). No administrator rights are needed. Run the same file again to update. To remove it, use Windows Settings, Apps, or `python installer/install.py --uninstall`. Your results stay in the `NeuralWRF` folder in your home folder.

What the installer decides for you:

- newest PyTorch (CUDA 13.2) for GTX 16, RTX 20 and later cards with driver 580 or newer;
- the CUDA 12.6 build for older cards or drivers;
- the processor build otherwise, or whenever a card's build installs but fails a real calculation.

How the program decides what to offer is described in [docs/APP.md](docs/APP.md).

## What works today

| Capability | Evidence |
|---|---|
| Compressible 2-D/3-D dynamics, split-explicit RK3, float32 | All six density-current measures within 1% of the published 25 m solution on a 50 m grid |
| Accuracy | Second-order convergence to an exact gravity-wave solution (first order for w with WRF's default off-centring) |
| Conservation | Dry mass and heat to round-off for any closure, including an untrained network |
| Warm-rain convection | DCMIP2016 supercell splits by 60 min; peak updraft 41 to 42 m/s; water closed to about 2e-8 in float32 |
| Learned subgrid closure | Error score 29% lower (95% interval 26 to 33%) on 17 unseen events, for about 12% more compute |
| Reproducibility | Bitwise restarts, strict configuration schema, run manifest with hashes |

Details and limits: [docs/VERIFICATION.md](docs/VERIFICATION.md), [docs/CLOSURE_CARD.md](docs/CLOSURE_CARD.md). Equations and design decisions: [docs/DESIGN.md](docs/DESIGN.md). What comes next: [docs/ROADMAP.md](docs/ROADMAP.md).

## For developers

```bash
pip install -e ".[dev]"     # after installing the PyTorch build for your card
pytest                      # one to two minutes on a laptop CPU
```

### Command line

```bash
neuralwrf app                                                  # the desktop program
neuralwrf doctor                                               # the same computer test, as text
neuralwrf modules                                              # installed physics and where each is valid
neuralwrf check     configs/supercell_2km.yaml                 # preflight
neuralwrf benchmark configs/supercell_1km.yaml                 # speed and GPU memory on your machine
neuralwrf run       configs/supercell_2km.yaml -o runs/storm   # 2 h storm, about 3 min on two CPU cores
neuralwrf run       configs/straka_100m.yaml   -o runs/straka
neuralwrf run       configs/density_current_400m_neural.yaml -o runs/neural
```

Each run folder holds `output.nc` (CF-style NetCDF), `monitor.jsonl` (Courant numbers, extrema, budgets), a restart file and `manifest.json`. CUDA is used when present; set `compute.device` to choose.

## Use from Python

```python
import torch
from neuralwrf import cases
from neuralwrf.dynamics import Dycore, DynamicsOptions
from neuralwrf.grid import Grid

grid = Grid.uniform(256, 1, 64, 25600.0, 1000.0, 6400.0)
base, state = cases.warm_bubble(grid)
core = Dycore(grid, base, DynamicsOptions())
state.Th_p.requires_grad_(True)
s = state
for _ in range(10):
    s = core.step(s, dt=1.0)
core.primitives(s)["w"].max().backward()      # sensitivity of the peak updraft to the initial heat field
print(state.Th_p.grad.shape)
```

## Retrain the closure

```bash
python scripts/make_closure_data.py data/              # 55 reference runs, about 10 min on two CPU cores
python scripts/train_closure.py data/ fit/neural_0.pt --seed 0      # about 25 min per seed on CPU
python scripts/evaluate_closure.py data/ fit/ fit/evaluation.json   # needs seeds 0-2 and --kind tuned as tuned_0.pt
```

Training peaks at about 7.5 GB of memory; `--low-memory` brings that to about 3.3 GB and takes 1.8 times as long. `neuralwrf train OUTPUT` does all three steps for one seed.

## Layout

```
neuralwrf/
  dynamics.py operators.py grid.py state.py    numerical core, no I/O
  closures/                                    flux-form mixing: conventional and learned
  physics/                                     Kessler microphysics
  registry.py config.py                        module contracts, configuration schema
  simulation.py diagnostics.py io.py cli.py    running, budgets, output, restart
  app/                                         computer test, planner, local server, interface
  training/                                    coarse-graining, coupled rollout training
  analytic.py cases.py                         exact solutions and idealised cases
installer/ configs/ scripts/ tests/ results/ docs/
```

No licence has been chosen yet, so by default others may not reuse the code. The bundled Archivo typeface is under the SIL Open Font License (`neuralwrf/app/static/archivo-LICENSE.txt`).
