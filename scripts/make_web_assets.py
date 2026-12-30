"""Write the data files of the website from the PyTorch model: the answer key for the visitor's check and the network weights.

    python scripts/make_web_assets.py
"""
import ctypes
import json
import shutil
import subprocess
import tempfile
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


# every process at once: ice, charge and lightning, chemistry, land, sun, rotation, open edges. There is no PyTorch twin of these,
# so the answers come from the same C source in double precision; tests/test_web_physics.py checks that source against physical laws.
PAR = "PS F ZRAT GU GV RIM ICE ELEC CHEM SFC TS OCEAN OML OLAPSE Z0 WET SUN LAT DAY HOUR COOL PBLH BUB BUBR DP RP ZP SMOKE NOX SRC O3 BREAK LOG10 ALB NOISE".split()
FULL = dict(init=[2, 16, 16, 20, 64e3, 64e3, 20e3, 10.0, 0, 0, 0, 500.0, 500.0, 0, 1], steps=120,
            par=dict(PS=1e5, F=5e-5, ZRAT=0.2, GU=5, RIM=4, ICE=1, ELEC=1, CHEM=1, SFC=2, TS=305, OML=50, OLAPSE=0.14, Z0=0.1, WET=0.4, SUN=1, LAT=17,
                     DAY=135, HOUR=12, COOL=1, BUB=5, BUBR=12e3, SMOKE=20, NOX=50, SRC=6000, O3=40, BREAK=0.25, LOG10=1, ALB=0.2))


def full_profile():
    z = (np.arange(20) + 0.5) * 1000
    s = (np.minimum(z, 12e3) / 12e3) ** 1.25
    th = np.where(z < 12e3, 300 + 43 * s, 343 * np.exp(9.81 * (z - 12e3) / (1004.5 * 213)))
    return dict(th=th.round(3).tolist(), qv=(0.0165 * np.exp(-((z / 3200) ** 1.1))).round(6).tolist(), u=(0.8 * np.minimum(z, 8e3) / 1e3 - 3).round(2).tolist(), v=(0 * z).tolist())


def native(kind):
    """The website's C source as a library; kind is float or double."""
    so = Path(tempfile.mkdtemp()) / f"core_{kind}.so"
    cc = shutil.which("clang") or shutil.which("cc") or shutil.which("gcc")
    subprocess.run([cc, "-O2", "-w", "-shared", "-fPIC", f"-Dreal={kind}", "-o", str(so), str(OUT / "core.c"), "-lm"], check=True)
    lib, c = ctypes.CDLL(str(so)), ctypes.c_double if kind == "double" else ctypes.c_float
    for n in ("nw_field", "nw_rain", "nw_map", "nw_phi", "nw_weights"):
        getattr(lib, n).restype = ctypes.POINTER(c)
    for n in ("nw_base", "nw_heat", "nw_emax", "nw_cosz"):
        getattr(lib, n).restype = ctypes.c_double
    lib.nw_diagnose.restype = ctypes.POINTER(ctypes.c_double)
    lib.nw_cosz.argtypes = [ctypes.c_double] * 3
    lib.nw_param.argtypes, lib.nw_input.argtypes = [ctypes.c_int, ctypes.c_double], [ctypes.c_int, ctypes.c_int, ctypes.c_double]
    lib.nw_init.argtypes = [ctypes.c_int] * 4 + [ctypes.c_double] * 9 + [ctypes.c_int] * 2
    return lib


def full(kind):
    lib, prof = native(kind), full_profile()
    for i in range(48):
        lib.nw_param(i, float(FULL["par"].get(PAR[i], 0)) if i < len(PAR) else 0.0)
    for w, n in enumerate(("th", "qv", "u", "v")):
        for k, x in enumerate(prof[n]):
            lib.nw_input(w, k, x)
    assert lib.nw_init(*FULL["init"]) == 0
    lib.nw_step(FULL["steps"])
    sy, sz, hy = (lib.nw_layout(i) for i in range(3))
    get = lambda f, nk: np.ctypeslib.as_array(lib.nw_field(f), (sz * nk,)).reshape(nk, -1, sy)[:, hy:hy + 16, 3:19].astype(float).ravel()
    return [get(3, 21), get(4, 20)] + [get(5 + n, 20) for n in (1, 2, 3, 4, 5, 6, 9, 10)], lib.nw_heat(9)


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
    ref, flashes = full("double")
    sgl, _ = full("float")
    assert flashes > 0 and all(np.abs(r).max() > 0 for r in ref), "a process of the full case did nothing, so it would not be tested"
    err = max(float(np.abs(a - b).max() / np.abs(b).max()) for a, b in zip(sgl, ref))
    meta["full"] = dict(**FULL, prof=full_profile(), sizes=[r.size for r in ref], single_error=err, limit=max(5 * err, 1e-2))
    parts.append(np.concatenate(ref).astype("<f4"))
    (OUT / "reference.bin").write_bytes(b"".join(p.tobytes() for p in parts))
    sd = NeuralMixedClosure.load().net.state_dict()
    w = np.concatenate([np.concatenate([sd[f"{i}.weight"].numpy().ravel(), sd[f"{i}.bias"].numpy()]) for i in (0, 2, 4)])
    (OUT / "weights.bin").write_bytes(w.astype("<f4").tobytes())
    (OUT / "reference.json").write_text(json.dumps(meta, indent=1))
    print({k: (v["single_error"], v["limit"]) for k, v in meta.items()}, "flashes", flashes, len(w), "weights")
