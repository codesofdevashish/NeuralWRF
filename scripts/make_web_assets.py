"""Write the data files of the website from the PyTorch model: the answer key for the visitor's check and the network weights.

    python scripts/make_web_assets.py
"""
import json
from pathlib import Path

import numpy as np
import torch

from neuralwrf import cases
from neuralwrf.closures import ConstantK, NeuralMixedClosure
from neuralwrf.dynamics import Dycore, DynamicsOptions
from neuralwrf.grid import Grid
from neuralwrf.physics import Kessler
from neuralwrf.simulation import Model

OUT = Path(__file__).resolve().parents[1] / "web/engine"
# (kind, nx, ny, nz, lx, ly, lz, dt, amplitude, shear or stability, qv_max, K, K scalar, neural, interval), steps
STORM = dict(init=[1, 20, 20, 20, 40e3, 40e3, 20e3, 10.0, 3.0, 30.0, 0.014, 500.0, 1500.0, 0, 1], steps=240)     # 40 min: long enough for rain to fall
OUTFLOW = dict(init=[0, 128, 1, 16, 51200.0, 1000.0, 6400.0, 4.0, -15.0, 0.0, 0.0, 75.0, 75.0, 1, 4], steps=60)


def storm(dtype):
    g = Grid.uniform(20, 20, 20, 40e3, 40e3, 20e3, dtype=dtype)
    b, s = cases.supercell(g)
    return Model(Dycore(g, b, DynamicsOptions(n_water=3)), ConstantK(500.0, K_scalar=1500.0, relative_to_base_wind=True), Kessler()), s, 10.0


def outflow(dtype):
    g = Grid.uniform(128, 1, 16, 51200.0, 1000.0, 6400.0, dtype=dtype)
    b, s = cases.density_current(g)
    return Model(Dycore(g, b), NeuralMixedClosure.load().to(dtype).requires_grad_(False), closure_interval=4), s, 4.0


def advance(make, dtype, steps):
    m, s, dt = make(dtype)
    with torch.no_grad():
        for _ in range(steps):
            s = m.step(s, dt)
    return s


def key(s, water):
    return np.concatenate([x.double().numpy().ravel() for x in ((s.W, *[s.Q[:, i] for i in range(3)]) if water else (s.W, s.Th_p))])


if __name__ == "__main__":
    parts, meta = [], {}
    for name, make, spec, water in (("storm", storm, STORM, True), ("outflow", outflow, OUTFLOW, False)):
        ref = key(advance(make, torch.float64, spec["steps"]), water)
        sgl = key(advance(make, torch.float32, spec["steps"]), water)
        nx, ny, nz = spec["init"][1:4]
        sizes = [nx * ny * (nz + 1)] + [nx * ny * nz] * (3 if water else 1)
        err, a = 0.0, 0
        for n in sizes:                                  # largest error of any field, relative to that field's peak
            peak = np.abs(ref[a:a + n]).max()
            assert peak > 0, "a field of the answer key is empty, so it would test nothing"
            err = max(err, float(np.abs(sgl[a:a + n] - ref[a:a + n]).max() / peak))
            a += n
        meta[name] = dict(**spec, sizes=sizes, single_error=err, limit=max(20 * err, 1e-3))
        parts.append(ref.astype("<f4"))
    (OUT / "reference.bin").write_bytes(b"".join(p.tobytes() for p in parts))
    sd = NeuralMixedClosure.load().net.state_dict()
    w = np.concatenate([np.concatenate([sd[f"{i}.weight"].numpy().ravel(), sd[f"{i}.bias"].numpy()]) for i in (0, 2, 4)])
    (OUT / "weights.bin").write_bytes(w.astype("<f4").tobytes())
    (OUT / "reference.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1), len(w), "weights")
