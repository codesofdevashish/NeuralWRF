"""Test one device: does it give the right answer, how fast is it, how much memory does it need.

Run as a child process: ``python -m neuralwrf.app.selftest --device cuda --work DIR``. The parent is
``run_selftest``. A device is offered to the user only if its answer agrees with a double-precision
CPU reference about as well as single precision on the CPU does.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import psutil

from .. import __version__
from .paths import config_dir
from .probe import _QUIET, probe

FORMAT = 2                          # raise when the test changes, so that every computer is tested again
NAMES = {"cpu": "Processor", "cuda": "NVIDIA or AMD graphics card", "mps": "Apple graphics", "xpu": "Intel graphics"}


# ---------------------------------------------------------------------------- child process
def _child(device: str, work: Path):
    import numpy as np
    import torch

    from .. import cases
    from ..cli import _sync
    from ..closures import ConstantK, NeuralMixedClosure
    from ..diagnostics import budgets
    from ..dynamics import Dycore, DynamicsOptions
    from ..grid import Grid
    from ..physics import Kessler
    from ..simulation import Model, _is_out_of_memory

    dev = torch.device(device)
    say = lambda **k: print(json.dumps(k), flush=True)
    res = dict(device=device, name=NAMES[device], torch=torch.__version__)
    if device == "cuda":
        res["name"] = torch.cuda.get_device_name(0)
        res["memory_total"] = int(torch.cuda.get_device_properties(0).total_memory)

    def storm(nx, nz=40, dtype=torch.float32, dt=10.0):
        g = Grid.uniform(nx, nx, nz, nx * 2000.0, nx * 2000.0, 20e3, dtype=dtype, device=dev)
        b, s = cases.supercell(g)
        c = Dycore(g, b, DynamicsOptions(n_water=3))
        return Model(c, ConstantK(500.0, K_scalar=1500.0, relative_to_base_wind=True), Kessler()), s, dt, nx * nx * nz

    def slice_(nx, nz, closure, dtype=torch.float32):
        g = Grid.uniform(nx, 1, nz, 51200.0, 1000.0, 6400.0, dtype=dtype, device=dev)
        b, s = cases.density_current(g)
        return Model(Dycore(g, b), closure, closure_interval=4), s, g.dx / 100.0, nx * nz

    def advance(m, s, dt, n):
        with torch.no_grad():
            for _ in range(n):
                s = m.step(s, dt)
        _sync(dev)
        return s

    # 1. correctness -----------------------------------------------------------------------
    say(stage="Checking the physics")
    g = Grid.uniform(16, 1, 12, 16e3, 1e3, 12e3, device=dev)
    b, s = cases.rest(g)
    s = advance(Model(Dycore(g, b)), s, 10.0, 10)
    rest = max(float(t.abs().max()) for t in (s.U, s.W, s.rho_p, s.Th_p))

    def answer(dtype):
        m, s, dt, _ = storm(20, 20, dtype)
        b0 = budgets(m.core, s)
        s = advance(m, s, dt, 240)                       # 40 min of storm: rain has formed and is falling
        b1 = budgets(m.core, s)
        return (s.W.detach().cpu().double().numpy(), s.Q.detach().cpu().double().numpy(),
                abs(b1["dry_mass"] / b0["dry_mass"] - 1), abs(b1["water_plus_rain"] / b0["water_plus_rain"] - 1))

    ref = work / "reference.npz"
    if device == "cpu":
        W, Q, _, _ = answer(torch.float64)
        np.savez(ref, W=W, Q=Q)
    r = np.load(ref)
    W, Q, dm, dq = answer(torch.float32)
    rel = lambda a, k: float(np.abs(a - r[k]).max() / np.abs(r[k]).max())
    err = max(rel(W, "W"), rel(Q, "Q"))
    if device == "cpu":
        (work / "single_error.json").write_text(json.dumps(err))
    limit = max(20 * json.loads((work / "single_error.json").read_text()), 1e-4)
    net = NeuralMixedClosure.load().to(dev).requires_grad_(False)
    m, s, dt, _ = slice_(128, 16, net)
    s = advance(m, s, dt, 20)
    net_ok = bool(torch.isfinite(s.Th_p).all())
    try:
        torch.zeros(2, dtype=torch.float64, device=dev).sum().item()
        double = True
    except (TypeError, RuntimeError):
        double = False
    checks = dict(at_rest=rest, error=err, error_limit=limit, dry_mass=dm, water=dq, network=net_ok, double=double)
    res.update(checks=checks, ok=bool(np.isfinite(err) and rest == 0.0 and err <= limit and dm < 1e-5 and dq < 1e-5 and net_ok))
    if not res["ok"]:
        res["reason"] = "Its answers do not agree with the processor's, so it is switched off."
        (work / f"{device}.json").write_text(json.dumps(res))
        return

    # 2. speed ------------------------------------------------------------------------------
    def rate(make):
        m, s, dt, cells = make()
        s = advance(m, s, dt, 1)
        n, t0 = 0, time.perf_counter()
        spent = lambda: time.perf_counter() - t0
        while n < 1 or (n < 3 and spent() < 3) or (spent() < 0.7 and n < 400):
            s = advance(m, s, dt, 4 if m.interval == 4 else 1)
            n += 4 if m.interval == 4 else 1
        return cells * n / (time.perf_counter() - t0), cells

    f64 = torch.float64
    kinds = {
        "storm": [lambda n=n: storm(n) for n in (16, 32, 64, 128, 192, 256)],
        "slice": [lambda n=n, k=k: slice_(n, k, ConstantK(75.0)) for n, k in ((128, 16), (512, 64), (1024, 128), (2048, 256), (4096, 512))],
        "slice_neural": [lambda n=n, k=k: slice_(n, k, net) for n, k in ((128, 16), (256, 32))],
        "slice_double": [lambda n=n, k=k: slice_(n, k, ConstantK(75.0), f64) for n, k in ((300, 20), (1200, 80))] if double else [],
    }
    speed, threads = {}, {}
    begin = time.perf_counter()                          # on a slow or busy computer, measure less rather than wait long
    late = lambda: time.perf_counter() - begin > 45
    cores = psutil.cpu_count(logical=False) or 1
    for kind, makes in kinds.items():
        if not makes:
            continue
        say(stage=f"Timing {'3-D storms' if kind == 'storm' else '2-D slices'}")
        if device == "cpu":                              # more threads are not always faster
            probe_case = makes[min(1, len(makes) - 1)]
            options = [cores] if late() else sorted({1, max(1, cores // 2), cores})
            trial = {}
            for n in options:
                torch.set_num_threads(n)
                trial[n] = rate(probe_case)[0]
            threads[kind] = max(trial, key=trial.get)
            torch.set_num_threads(threads[kind])
        table = []
        for make in makes:
            if table and late():
                break
            if table:                                    # skip sizes that would make the test itself slow
                next_cells = table[-1][0] * 4
                if next_cells * 4 / table[-1][1] > (4.0 if device == "cpu" else 3.0) and len(table) > 1:
                    break
            try:
                v, cells = rate(make)
            except Exception as e:
                if _is_out_of_memory(e) and table:
                    break
                raise
            table.append([cells, v])
        speed[kind] = table

    # 3. memory -----------------------------------------------------------------------------
    say(stage="Measuring memory")
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        m, s, dt, cells = storm(96)
        advance(m, s, dt, 2)
        per_cell = torch.cuda.max_memory_reserved() / cells
    else:
        proc, peak, stop = psutil.Process(), [0], threading.Event()
        before = proc.memory_info().rss
        m, s, dt, cells = storm(96)

        def watch():
            while not stop.is_set():
                peak[0] = max(peak[0], proc.memory_info().rss)
                time.sleep(0.002)
        th = threading.Thread(target=watch)
        th.start()
        advance(m, s, dt, 2)
        stop.set()
        th.join()
        per_cell = (peak[0] - before) / cells
    res.update(speed=speed, threads=threads, bytes_per_cell=max(650.0, 1.15 * per_cell))
    (work / f"{device}.json").write_text(json.dumps(res))


def _candidates():
    import torch
    c = ["cpu"]
    if torch.cuda.is_available():
        c.append("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        c.append("mps")
    if getattr(torch, "xpu", None) and torch.xpu.is_available():
        c.append("xpu")
    print(json.dumps(dict(devices=c, torch=torch.__version__, cuda_build=torch.version.cuda, cuda_arch=torch.cuda.get_arch_list() if torch.cuda.is_available() else [])))


# ---------------------------------------------------------------------------- parent process
def fingerprint(hw: dict) -> str:
    """Changes when a retest is needed: other hardware, driver, PyTorch or NeuralWRF version."""
    from importlib import metadata
    try:
        tv = metadata.version("torch")
    except metadata.PackageNotFoundError:
        tv = "missing"
    g = ";".join(f"{x['name']}|{x['driver']}" for x in hw["nvidia"])
    return f"{FORMAT}|{__version__}|{tv}|{hw['cpu']}|{hw['cores']}|{round(hw['ram_total'] / 2 ** 30)}|{g}"


def profile_path() -> Path:
    return config_dir() / "machine.json"


def load_profile():
    try:
        p = json.loads(profile_path().read_text(encoding="utf-8"))
        return p if p.get("format") == FORMAT else None
    except (OSError, ValueError):
        return None


def save_profile(p):
    tmp = profile_path().with_suffix(".tmp")
    tmp.write_text(json.dumps(p, indent=1), encoding="utf-8")
    tmp.replace(profile_path())


def _spawn(args, on_line=lambda d: None, timeout=420):
    """Run a child and return (exit code, last lines of its error output)."""
    p = subprocess.Popen([sys.executable, "-m", "neuralwrf.app.selftest", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, **_QUIET)
    err: list[str] = []
    reader = threading.Thread(target=lambda: err.extend(p.stderr), daemon=True)
    reader.start()
    killer = threading.Timer(timeout, p.kill)
    killer.start()
    try:
        for line in p.stdout:
            try:
                on_line(json.loads(line))
            except ValueError:
                pass
        code = p.wait()
    finally:
        killer.cancel()
    reader.join(2)
    return code, "".join(err[-12:]).strip()


def run_selftest(on_progress=lambda text: None) -> dict:
    """Test every device this PyTorch can see and store the result as the machine's profile."""
    t0 = time.time()
    on_progress("Looking at the hardware")
    hw, found = probe(), {}
    busy = psutil.cpu_percent(1.0) > 35                  # someone else is working: timings will be pessimistic
    code, err = _spawn(["--list"], found.update)
    if code or "devices" not in found:
        raise RuntimeError(f"PyTorch could not start: {err.splitlines()[-1] if err else f'exit code {code}'}")
    devices = {}
    with tempfile.TemporaryDirectory() as tmp:
        for d in found["devices"]:
            label = "processor" if d == "cpu" else "graphics card"
            code, err = _spawn(["--device", d, "--work", tmp],
                               lambda m, label=label: on_progress(f"{m['stage']} on the {label}") if "stage" in m else None)
            f = Path(tmp) / f"{d}.json"
            if code == 0 and f.exists():
                devices[d] = json.loads(f.read_text())
            else:
                last = err.splitlines()[-1] if err else "no answer in time" if code in (-9, 1) else f"exit code {code}"
                devices[d] = dict(device=d, name=NAMES[d], ok=False, reason=f"It stopped during the test, so it is switched off. ({last[:200]})")
            if d == "cpu" and not devices[d]["ok"]:
                break
    p = dict(format=FORMAT, fingerprint=fingerprint(hw), tested=time.time(), took=time.time() - t0, hardware=hw, busy=busy,
             torch=found["torch"], cuda_build=found.get("cuda_build"), devices=devices, calibration={})
    save_profile(p)
    on_progress("Done")
    return p


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--list", action="store_true")
    a.add_argument("--device")
    a.add_argument("--work", type=Path)
    o = a.parse_args()
    _candidates() if o.list else _child(o.device, o.work)
