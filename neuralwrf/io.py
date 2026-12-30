"""CF-style NetCDF output, bitwise checkpoints and provenance manifests."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

import numpy as np
import torch

from . import __version__
from .state import VARIABLES, State


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class NetCDFWriter:
    """Appends instantaneous fields; staggered variables keep their own coordinates."""
    DIMS = {"centre": ("time", "z", "y", "x"), "x_face": ("time", "z", "y", "xu"), "y_face": ("time", "z", "yv", "x"),
            "z_face": ("time", "zw", "y", "x"), "surface": ("time", "y", "x")}

    def __init__(self, path, core, species, attrs, append=False):
        import netCDF4
        self.core, self.species = core, tuple(species)
        self.names = ["rho_d", "u", "v", "w", "theta", "p", "p_pert", *self.species, "rain_accum"]
        g = core.g
        if append and Path(path).exists():
            try:
                self.nc = netCDF4.Dataset(path, "a")
                return
            except OSError:                              # the process was killed while writing
                Path(path).replace(Path(path).with_name("output_damaged.nc"))
        self.nc = nc = netCDF4.Dataset(path, "w")
        nc.setncatts({"Conventions": "CF-1.11", "source": f"NeuralWRF {__version__}", **attrs})
        nc.createDimension("time", None)
        coords = {"x": g.x, "xu": g.x - g.dx / 2, "y": g.y, "yv": g.y - g.dy / 2, "z": g.zc, "zw": g.zf}
        for n, a in coords.items():
            nc.createDimension(n, len(a))
            v = nc.createVariable(n, "f8", (n,))
            v.units, v.axis = "m", n[0].upper()
            v.long_name = {"x": "cell centre", "xu": "x face", "y": "cell centre", "yv": "y face",
                           "z": "height of cell centre", "zw": "height of cell interface"}[n]
            if n[0] == "z":
                v.positive, v.standard_name = "up", "height"
            v[:] = a
        t = nc.createVariable("time", "f8", ("time",))
        t.units, t.calendar, t.axis = "seconds since 2000-01-01 00:00:00", "standard", "T"
        t.comment = "idealised run; the reference date carries no meaning"
        for n in self.names:
            units, loc, desc = VARIABLES[n]
            v = nc.createVariable(n, "f4", self.DIMS[loc], zlib=True, complevel=3)
            v.units, v.long_name = units, desc
            v.cell_methods = "time: sum (since start of run)" if n == "rain_accum" else "time: point"
        b = nc.createVariable("theta_base", "f8", ("z",))
        b.units, b.long_name = "K", "base-state moist potential temperature"
        b[:] = core.base.theta_m.cpu().double().numpy().ravel()

    def write(self, s: State):
        from .constants import RV_RD
        c = self.core
        # after a resume, records later than the checkpoint are overwritten in place
        k = int(np.searchsorted(np.ma.filled(self.nc["time"][:], np.inf), s.time - 1e-6))
        pr = c.primitives(s)
        d = lambda t: t.cpu().double()
        thm = d(pr["thm_p"]) + d(c.base.theta_m)
        qv = d(pr["q"][:, 0]) if c.opt.n_water else 0.0
        p = c.pressure(s)
        out = {"rho_d": pr["rho"], "u": pr["u"], "v": pr["v"], "w": pr["w"], "theta": thm / (1 + RV_RD * qv),
               "p": p, "p_pert": p - c.base.p, "rain_accum": s.rain,
               **{n: pr["q"][:, i] for i, n in enumerate(self.species)}}
        self.nc["time"][k] = s.time
        for n in self.names:
            self.nc[n][k] = out[n][0].detach().cpu().numpy()
        self.nc.sync()

    def close(self):
        self.nc.close()


def save_checkpoint(path, s: State, config: dict):
    tmp = Path(str(path) + ".tmp")
    torch.save({"format": 1, "state": {k: v.cpu() for k, v in s.tensors().items()},
                "time": s.time, "step": s.step, "config": config}, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, device="cpu"):
    b = torch.load(path, map_location=device, weights_only=True)
    if b.get("format") != 1:
        raise ValueError(f"unsupported checkpoint format {b.get('format')}")
    return State(**b["state"], time=b["time"], step=b["step"]), b["config"]


def git_commit():
    try:
        here = Path(__file__).resolve().parent
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, timeout=5)
        d = subprocess.run(["git", "status", "--porcelain"], cwd=here, capture_output=True, text=True, timeout=5)
        return (r.stdout.strip() + ("-dirty" if d.stdout.strip() else "")) if r.returncode == 0 else None
    except Exception:
        return None


def manifest(config: dict, modules, device, extra=None) -> dict:
    return {
        "neuralwrf_version": __version__, "code_commit": git_commit(),
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "config": config,
        "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "modules": [{"id": m.id, "version": m.version, "maturity": m.maturity, "envelope": m.envelope} for m in modules],
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                        "platform": platform.platform(), "device": str(device),
                        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
                        "threads": torch.get_num_threads()},
        **(extra or {}),
    }
