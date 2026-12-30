"""Decide what this computer can do, from its measured profile and its free memory right now.

Pure functions, no torch: easy to test against made-up machines.
"""
from __future__ import annotations

import math

GiB = 2 ** 30
STARTUP_S = {"cpu": 4.0, "cuda": 8.0, "mps": 8.0, "xpu": 8.0}
BUDGETS = (("quick", "Quick", 3 * 60), ("balanced", "Balanced", 20 * 60), ("detailed", "Detailed", 3 * 3600))
DEVICE_LABEL = {"cpu": "processor", "cuda": "graphics card", "mps": "Apple graphics", "xpu": "Intel graphics"}
TRAIN_MEMORY = {"standard": 7.6 * GiB, "low": 3.3 * GiB}       # peak of `neuralwrf train`, measured on CPU
TRAIN_REFERENCE = (2048, 3.5e5, 1550.0)                         # cells, cell-steps/s and seconds of the reference machine

EXPERIMENTS = {
    "supercell": dict(
        title="Splitting supercell",
        about="A rotating thunderstorm grows from a warm bubble in sheared, humid air and splits in two. 3-D, with rain. 2 h of storm time.",
        dims=3, precision="float32", kind="storm", spacings=[4000, 2000, 1000, 500, 250],
        params=dict(
            shear=dict(label="Wind shear", units="m/s over the lowest 5 km", min=0, max=45, step=1, default=30,
                       help="Weak shear gives short-lived storms. Strong shear makes them rotate and split."),
            qv_max=dict(label="Low-level humidity", units="g/kg", min=8, max=18, step=0.5, default=14, help="More vapour feeds a stronger storm."),
            amplitude=dict(label="Starting bubble", units="K warmer", min=1, max=5, step=0.5, default=3, help="The push that starts the storm."))),
    "density_current": dict(
        title="Cold outflow",
        about="A pool of cold air falls, hits the ground and races outward as a gust front. 2-D, dry. 15 min.",
        dims=2, precision="float32", kind="slice", spacings=[400, 200, 100, 50, 25],
        params=dict(
            amplitude=dict(label="Cold pool", units="K", min=-16, max=-5, step=1, default=-15, help="Colder air moves faster."),
            brunt_vaisala=dict(label="Stability", units="1/s", min=0, max=0.006, step=0.001, default=0, help="Stable air resists the overturning."))),
    "gravity_wave": dict(
        title="Gravity wave",
        about="A tiny warm patch sends out ripples through a deep, calm layer. It has an exact solution, so it checks accuracy. 2-D, 30 min.",
        dims=2, precision="float64", kind="slice_double", spacings=[2000, 1000, 500, 250], params={}),
}
NEURAL_SPACINGS = (400, 200)        # the only grids on which the learned scheme has been scored


def build_config(name: str, spacing: float, params: dict | None = None, neural: bool = False,
                 device: str = "cpu", threads: int = 0) -> dict:
    """The full, reproducible configuration behind a choice in the interface."""
    e = EXPERIMENTS[name]
    if spacing not in e["spacings"]:
        raise ValueError(f"{name} is not offered at {spacing} m")
    p = {}
    for k, v in (params or {}).items():
        if k not in e["params"]:
            raise ValueError(f"unknown option {k!r}")
        lim = e["params"][k]
        v = float(v)
        if not (math.isfinite(v) and lim["min"] <= v <= lim["max"]):
            raise ValueError(f"{lim['label']} must lie between {lim['min']} and {lim['max']} {lim['units']}")
        p[k] = v
    numerics, dx = {"acoustic_substeps": 6}, float(spacing)
    if name == "supercell":
        if "qv_max" in p:
            p["qv_max"] /= 1000.0
        n = round(128000 / dx)
        grid = dict(nx=n, ny=n, nz=40, lx=128000.0, ly=128000.0, lz=20000.0)
        time = dict(dt=min(7.5, dx / 200), duration=7200.0, output_interval=300.0, monitor_interval=60.0)
        modules = {"turbulence.constant_k": dict(K=500.0, K_scalar=1500.0, relative_to_base_wind=True), "microphysics.kessler": {}}
        p["wind"] = "dcmip"
    elif name == "density_current":
        grid = dict(nx=round(51200 / dx), nz=round(6400 / dx), lx=51200.0, lz=6400.0)
        time = dict(dt=dx / 100, duration=900.0, output_interval=60.0, monitor_interval=20.0)
        modules = {"turbulence.constant_k": dict(K=75.0)}
        if neural:
            if spacing not in NEURAL_SPACINGS:
                raise ValueError("the learned scheme has only been tested on 400 m and 200 m grids")
            modules = {"turbulence.neural_mixed": dict(weights="v1")}
            if dx == 400:                                # called every 4 steps, as scored
                numerics["closure_interval"] = 4
                time.update(duration=912.0, output_interval=48.0, monitor_interval=16.0)
    else:
        grid = dict(nx=round(300000 / dx), nz=round(20000 / dx), lx=300000.0, lz=10000.0)
        time = dict(dt=dx / 250, duration=1800.0, output_interval=120.0, monitor_interval=40.0)
        modules = {}
    if neural and name != "density_current":
        raise ValueError("the learned scheme has not been tested on this experiment")
    return dict(schema_version=1, name=f"{name}_{int(dx)}m", case=name, case_options=p, grid=grid, time=time,
                numerics=numerics, modules=modules, compute=dict(device=device, dtype=e["precision"], threads=threads))


def cost(cfg: dict) -> dict:
    g, t = cfg["grid"], cfg["time"]
    cells = g["nx"] * g.get("ny", 1) * g["nz"]
    frames = round(t["duration"] / t["output_interval"]) + 1
    return dict(cells=cells, steps=round(t["duration"] / t["dt"]), disk=int(cells * 4 * 10 * frames * 0.8))


def rate(table, cells: float) -> float:
    """Measured speed at this size: log-log interpolation, flat beyond the last measurement."""
    if cells <= table[0][0]:
        return table[0][1] * min(1.0, (cells / table[0][0]) ** 0.8)
    for (c0, v0), (c1, v1) in zip(table, table[1:]):
        if cells <= c1:
            f = math.log(cells / c0) / math.log(c1 / c0)
            return math.exp(math.log(v0) * (1 - f) + math.log(v1) * f)
    return table[-1][1]


def usable(profile) -> list[str]:
    return [d for d, r in (profile or {}).get("devices", {}).items() if r.get("ok")]


def memory(profile, device, live) -> float:
    """Bytes a run may use: free memory, less a share left for everything else."""
    if device == "cpu" or device in ("mps", "xpu") and "memory_total" not in profile["devices"][device]:
        return max(0.0, live["ram_available"] - max(1.0 * GiB, 0.15 * profile["hardware"]["ram_total"]))
    return 0.88 * live.get("gpu_free", profile["devices"][device]["memory_total"])


def estimate(profile, live, name, spacing, neural=False) -> dict:
    """Best device, time and memory for one grid."""
    e = EXPERIMENTS[name]
    cfg = build_config(name, spacing, neural=neural)
    c = cost(cfg)
    ways, too_big = [], []
    for d in usable(profile):
        r = profile["devices"][d]
        table = r["speed"].get("slice_neural" if neural else e["kind"])
        if not table:
            continue
        need = c["cells"] * r["bytes_per_cell"] * (2 if e["precision"] == "float64" else 1) + 0.3 * GiB
        have = memory(profile, d, live)
        if need > have:
            too_big.append((need, have, d))
            continue
        k = profile.get("calibration", {}).get(f"{d}/{e['kind']}", 1.0)
        ways.append((c["cells"] * c["steps"] / rate(table, c["cells"]) * k + STARTUP_S.get(d, 8.0), d, need))
    out = dict(spacing=spacing, **c)
    if ways:
        s, d, need = min(ways)
        out.update(ok=True, seconds=s, device=d, memory=need, threads=profile["devices"][d].get("threads", {}).get(e["kind"], 0))
        if c["disk"] > live["disk_free"] - GiB:
            out.update(ok=False, reason=f"Needs about {size(c['disk'])} of disk space, {size(live['disk_free'])} is free.")
    elif too_big:
        need, have, d = min(too_big, key=lambda x: x[0] - x[1])
        out.update(ok=False, memory=need, device=d, reason=f"Needs {size(need)} of memory, {size(have)} can be used on the {DEVICE_LABEL[d]}.")
    else:
        out.update(ok=False, reason="Needs double precision, which no tested device here offers." if e["precision"] == "float64"
                   else "No device on this computer passed the test.")
    return out


def plan(profile, live, name, neural=False) -> dict:
    """Every grid of an experiment with its cost here, and which one fits each patience level."""
    e = EXPERIMENTS[name]
    grids = [estimate(profile, live, name, dx, neural) for dx in e["spacings"] if not neural or dx in NEURAL_SPACINGS]
    fits = [g for g in grids if g["ok"]]
    picks = {}
    for key, _, budget in BUDGETS:
        inside = [g for g in fits if g["seconds"] <= budget]
        if inside:
            picks[key] = min(g["spacing"] for g in inside)
    default = picks.get("balanced") or picks.get("detailed") or (max(g["spacing"] for g in fits) if fits else None)
    return dict(experiment=name, neural=neural, grids=grids, picks=picks, default=default)


def features(profile, live) -> list[dict]:
    """One row per feature: state is on, limited or off, always with the reason and what would change it."""
    out, dev = [], profile["devices"]
    row = lambda id, title, state, why, fix="": out.append(dict(id=id, title=title, state=state, why=why, fix=fix))

    gpu = next((d for d in dev if d != "cpu"), None)
    nv = profile["hardware"]["nvidia"]
    if gpu and dev[gpu]["ok"]:
        s = [(dev[gpu]["speed"]["storm"][-1][1], dev["cpu"]["speed"]["storm"][-1][1])]
        x = s[0][0] / s[0][1]
        row("gpu", "Graphics card", "on" if x > 1.2 else "limited",
            f"{dev[gpu]['name']} agrees with the processor and is {x:.1f} times as fast on large storms." if x > 1.2 else
            f"{dev[gpu]['name']} gives right answers but is not faster than the processor, so it is used only where it wins.")
    elif gpu:
        row("gpu", "Graphics card", "off", dev[gpu]["reason"], "Update the graphics driver, then test again.")
    elif nv and not profile.get("cuda_build"):
        row("gpu", "Graphics card", "off", f"{nv[0]['name']} is present, but the installed PyTorch cannot use it.",
            "Run the NeuralWRF installer again: it picks the build for this card.")
    elif nv:
        row("gpu", "Graphics card", "off", f"{nv[0]['name']} is present, but PyTorch cannot reach it (driver {nv[0]['driver']}).",
            "Update the NVIDIA driver, then run the installer again.")
    else:
        row("gpu", "Graphics card", "off", "No supported graphics card was found. Everything runs on the processor.")

    if not dev.get("cpu", {}).get("ok"):
        row("run", "Experiments", "off", dev.get("cpu", {}).get("reason", "The processor was not tested."), "Reinstall NeuralWRF, then test again.")
        return out

    fmt = lambda g: f"{spacing(g['spacing'])} grid in {duration(g['seconds'])}"
    p = plan(profile, live, "density_current")
    ok = [g for g in p["grids"] if g["ok"]]
    fine = [g for g in ok if g["seconds"] <= BUDGETS[-1][2]]
    row("slices", "2-D experiments", "on" if len(ok) == len(p["grids"]) and fine and fine[-1] is ok[-1] else "limited" if ok else "off",
        f"Down to a {fmt(fine[-1])}." if fine else "Not enough free memory.", "" if ok else "Close other programs and look again.")
    p = plan(profile, live, "supercell")
    ok = [g for g in p["grids"] if g["ok"]]
    fine = [g for g in ok if g["seconds"] <= BUDGETS[-1][2]]
    if not ok:
        row("storms", "3-D storms", "off", p["grids"][0]["reason"], "Close other programs and look again.")
    else:
        best, state = (fine or ok[:1])[-1], "on"
        if best["spacing"] > 1000 or not fine:
            state = "limited"
        blocked = next((g for g in p["grids"] if not g["ok"]), None)
        slow = next((g for g in ok if g["seconds"] > BUDGETS[-1][2]), None)
        why = f"Finest within 3 h: {fmt(best)}." if fine else f"Even the coarsest takes {duration(best['seconds'])}."
        if slow:
            why += f" A {spacing(slow['spacing'])} grid would take {duration(slow['seconds'])}."
        if blocked:
            why += f" A {spacing(blocked['spacing'])} grid needs more free {'disk space' if 'disk' in blocked['reason'] else 'memory'}."
        row("storms", "3-D storms", state, why)
    row("neural", "Learned turbulence", "on", "Offered for cold outflows on 400 m and 200 m grids, where it has been tested.")
    dbl = [d for d in usable(profile) if dev[d]["checks"]["double"]]
    row("double", "Double precision", "on" if dbl else "off", "Used by the gravity-wave accuracy check." if dbl else "Not available here.")
    t = training(profile, live)
    row("train", "Train a turbulence scheme", {"standard": "on", "low": "limited", None: "off"}[t["mode"]], t["why"], t["fix"])
    return out


def training(profile, live) -> dict:
    """Training runs on the processor: its grids are too small for a graphics card to help."""
    have = live["ram_available"]
    cells, ref_rate, ref_s = TRAIN_REFERENCE
    speed = rate(profile["devices"]["cpu"]["speed"]["slice_neural"], cells) if profile["devices"].get("cpu", {}).get("ok") else 0
    if not speed:
        return dict(mode=None, seconds=None, why="The processor did not pass the test.", fix="")
    s = ref_s * ref_rate / speed
    if have > TRAIN_MEMORY["standard"] * 1.15:
        return dict(mode="standard", seconds=s, why=f"Takes {duration(s)} here.", fix="")
    if have > TRAIN_MEMORY["low"] * 1.15:
        return dict(mode="low", seconds=1.8 * s, why=f"Uses the low-memory method, which is slower: {duration(1.8 * s)}.",
                    fix=f"{size(TRAIN_MEMORY['standard'] * 1.15)} of free memory allows the faster one.")
    return dict(mode=None, seconds=None, why=f"Needs {size(TRAIN_MEMORY['low'] * 1.15)} of free memory, {size(have)} is free.",
                fix="Close other programs and look again.")


def calibrate(profile, device, kind, predicted, actual) -> None:
    """Pull later estimates towards what runs really take on this computer."""
    if predicted > 20 and actual > 20:
        key, old = f"{device}/{kind}", profile.setdefault("calibration", {})
        k = old.get(key, 1.0)
        old[key] = min(5.0, max(0.2, k * (actual / predicted) ** 0.6))


# --------------------------------------------------------------------------- wording
def spacing(m):
    return f"{m / 1000:g} km" if m >= 1000 else f"{m:g} m"


def size(b):
    return f"{b / GiB:.1f} GB" if b >= 0.95 * GiB else f"{b / 2 ** 20:.0f} MB"


def duration(s):
    if s < 50:
        return f"about {max(5, 5 * round(s / 5))} s"
    if s < 90 * 60:
        return f"about {max(1, round(s / 60))} min"
    if s < 48 * 3600:
        return f"about {s / 3600:.1f} h".replace(".0 h", " h")
    return f"about {s / 86400:.0f} days"
