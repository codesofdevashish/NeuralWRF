"""Training problem: density currents at 400 m learned from 100 m viscous solutions.

Cases are split by independent *event* (bubble size, strength, height, ambient
stability and shear), never by time slice of the same run.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..cases import density_current
from ..closures import ConstantK
from ..dynamics import Dycore, DynamicsOptions
from ..grid import Grid
from ..simulation import Model
from ..state import BaseState, State
from .coarse import coarsen_state, stack_base

RANGES = dict(amplitude=(-16.0, -5.0), xr=(2000.0, 5000.0), zr=(1200.0, 2400.0), zc=(2200.0, 3600.0),
              brunt_vaisala=(0.0, 0.006), shear=(-0.002, 0.002))


@dataclass(frozen=True)
class Problem:
    lx: float = 38400.0
    lz: float = 6400.0
    dx_fine: float = 100.0
    factor: int = 4
    dt_fine: float = 1.0
    dt_coarse: float = 4.0
    snapshot: float = 60.0
    duration: float = 900.0
    viscosity: float = 75.0        # physical viscosity of the benchmark, present at both resolutions

    def grid(self, coarse: bool, dtype=torch.float32, device="cpu"):
        dx = self.dx_fine * (self.factor if coarse else 1)
        return Grid.uniform(round(self.lx / dx), 1, round(self.lz / dx), self.lx, 1000.0, self.lz,
                            dtype=dtype, device=torch.device(device))


@dataclass
class CaseSet:
    params: list
    base: object                    # batched coarse BaseState
    truth: dict                     # name -> (T, B, ...) coarse-grained reference snapshots

    @property
    def n(self):
        return len(self.params)

    def state(self, it, idx) -> State:
        kw = {k: v[it][idx] for k, v in self.truth.items()}
        z = kw["rho_p"]
        return State(**kw, Q=z.new_zeros(z.shape[0], 0, *z.shape[1:]), rain=z.new_zeros(z.shape[0], 1, z.shape[-1]))

    def sub_base(self, idx):
        return type(self.base)(**{k: v[idx] for k, v in vars(self.base).items()})


def load_cases(folder, name) -> CaseSet:
    """Read a set written by scripts/make_closure_data.py."""
    d = torch.load(Path(folder) / f"data_{name}.pt", weights_only=True)
    return CaseSet(d["params"], BaseState(**d["base"]), d["truth"])


def sample_cases(n, seed, **override):
    rng = np.random.default_rng(seed)
    r = {**RANGES, **override}
    return [{k: float(rng.uniform(*v)) for k, v in r.items()} for _ in range(n)]


def make_dataset(params, prob: Problem = Problem(), log=lambda *_: None, on_step=lambda k, n: None) -> CaseSet:
    gf, gc = prob.grid(False), prob.grid(True)
    built = [density_current(gf, **p) for p in params]
    base_f = stack_base([b for b, _ in built])
    base_c = stack_base([density_current(gc, **p)[0] for p in params])
    s = State(**{n: torch.cat([getattr(x, n) for _, x in built]) for n in State.FIELDS})
    model = Model(Dycore(gf, base_f, DynamicsOptions(acoustic_substeps=6)), ConstantK(prob.viscosity, full_stress=True))
    every, total = round(prob.snapshot / prob.dt_fine), round(prob.duration / prob.dt_fine)
    snaps = [coarsen_state(s, prob.factor)]
    with torch.no_grad():
        for k in range(1, total + 1):
            s = model.step(s, prob.dt_fine)
            on_step(k, total)
            if k % every == 0:
                snaps.append(coarsen_state(s, prob.factor))
                log(f"reference run: {k}/{total} steps")
    if not torch.isfinite(s.Th_p).all():
        raise RuntimeError("a reference run became non-finite")
    names = ("rho_p", "U", "V", "W", "Th_p")
    return CaseSet(list(params), base_c, {n: torch.stack([getattr(x, n) for x in snaps]) for n in names})
