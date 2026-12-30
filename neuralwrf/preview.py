"""Small picture frames for the desktop app, written beside the full NetCDF output.

A frame is one compressed ``.npz`` with a few 2-D fields. ``index.jsonl`` lists the frames and the range of
every field, so that a whole run can be shown on one colour scale without opening each file.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MAX_SIDE = 640          # longest side stored; finer grids are thinned

# case -> panels: (field, title, units, colour map, plane)
PANELS = {
    "supercell": [("w5", "Updraft at 5 km", "m/s", "diverging", "xy"), ("rain", "Rain so far", "mm", "rain", "xy"),
                  ("w_xz", "Updraft, slice through the strongest storm", "m/s", "diverging", "xz"),
                  ("qr_xz", "Rain water, same slice", "g/kg", "rain", "xz")],
    "default": [("theta", "Temperature change (potential)", "K", "diverging", "xz"), ("w", "Vertical wind", "m/s", "diverging", "xz")],
}


def _thin(a):
    s = [max(1, -(-n // MAX_SIDE)) for n in a.shape]
    return a[::s[0], ::s[1]]


class FrameWriter:
    def __init__(self, folder, case, core, species):
        self.dir, self.core, self.species = Path(folder), core, list(species)
        self.panels = PANELS.get(case, PANELS["default"])
        self.dir.mkdir(parents=True, exist_ok=True)
        g = core.g
        meta = {"panels": [dict(zip(("name", "title", "units", "cmap", "plane"), p)) for p in self.panels],
                "x_km": [0.0, g.nx * g.dx / 1e3], "y_km": [0.0, g.ny * g.dy / 1e3], "z_km": [0.0, float(g.zf[-1]) / 1e3]}
        (self.dir / "meta.json").write_text(json.dumps(meta))
        self.index = self.dir / "index.jsonl"

    def _fields(self, s):
        g, pr = self.core.g, self.core.primitives(s)
        np_ = lambda t: t.detach().cpu().numpy().astype(np.float32)
        w = 0.5 * (pr["w"][0, 1:] + pr["w"][0, :-1])
        if self.panels is PANELS["supercell"]:
            k = int(np.argmin(np.abs(g.zf - 5000.0)))
            w5 = pr["w"][0, k]
            j = int(w5.max(1).values.argmax())               # the row that holds the strongest updraft
            return {"w5": np_(w5), "rain": np_(s.rain[0]), "w_xz": np_(w[:, j]),
                    "qr_xz": 1e3 * np_(pr["q"][0, self.species.index("qr"), :, j])}, {"slice_y_km": (j + 0.5) * g.dy / 1e3}
        j = g.ny // 2
        return {"theta": np_(pr["thm_p"][0, :, j]), "w": np_(w[:, j])}, {}

    def write(self, s):
        fields, extra = self._fields(s)
        fields = {k: _thin(v) for k, v in fields.items()}
        name = f"{s.step:08d}.npz"
        tmp = self.dir / (name + ".tmp")
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **fields)
        tmp.replace(self.dir / name)
        row = {"step": s.step, "time": s.time, "file": name, **extra,
               "range": {k: [float(v.min()), float(v.max())] for k, v in fields.items()}}
        old = [l for l in self.index.read_text().splitlines() if l and json.loads(l)["step"] < s.step] if self.index.exists() else []
        self.index.write_text("".join(l + "\n" for l in [*old, json.dumps(row)]))
