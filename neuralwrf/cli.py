"""Command line interface: ``neuralwrf run|check|modules|benchmark``."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

from . import __version__, config
from .diagnostics import ModelFailure, check
from .registry import REGISTRY, CompatibilityError
from .website import options as website_options
from .simulation import build, pick_device, run


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps":
        torch.mps.synchronize()


def benchmark(cfg, steps=5, device=None):
    """Time real steps of this configuration on this machine and report memory where the backend can."""
    dev = device or pick_device(cfg.compute.device)
    model, s, _, _ = build(cfg, dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    with torch.no_grad():
        for _ in range(2):
            s = model.step(s, cfg.time.dt)
        _sync(dev)
        t = time.perf_counter()
        for _ in range(steps):
            s = model.step(s, cfg.time.dt)
        _sync(dev)
        t = (time.perf_counter() - t) / steps
    cells = cfg.grid.nx * cfg.grid.ny * cfg.grid.nz
    r = {"device": str(dev), "cells": cells, "seconds_per_step": t, "cell_steps_per_second": cells / t,
         "projected_run_seconds": t * cfg.time.duration / cfg.time.dt, "speed_vs_real_time": cfg.time.dt / t}
    if dev.type == "cuda":
        r["peak_gpu_memory_GiB"] = torch.cuda.max_memory_allocated(dev) / 2 ** 30
    return r


def main(argv=None):
    p = argparse.ArgumentParser("neuralwrf")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run", help="run an experiment")
    a.add_argument("config"); a.add_argument("-o", "--output", required=True); a.add_argument("--restart")
    a.add_argument("--app", action="store_true", help=argparse.SUPPRESS)      # used by the desktop app
    a = sub.add_parser("check", help="preflight: validate configuration, modules and initial state")
    a.add_argument("config")
    a = sub.add_parser("benchmark", help="time this configuration on this machine")
    a.add_argument("config"); a.add_argument("--steps", type=int, default=5); a.add_argument("--device")
    a = sub.add_parser("train", help="train a new subgrid closure on this computer and score it on unseen events")
    a.add_argument("output"); a.add_argument("--seed", type=int, default=0)
    a.add_argument("--low-memory", action="store_true"); a.add_argument("--short", action="store_true", help="tiny run that only proves it works")
    a = sub.add_parser("app", help="open the desktop application")
    a.add_argument("--no-window", action="store_true", help="only print the address")
    a = sub.add_parser("web", help="open the browser model (WRF, HWRF, lightning, chemistry) on this computer, with your own weather files by path")
    website_options(a)
    sub.add_parser("doctor", help="test this computer and list what it can run")
    sub.add_parser("modules", help="list installed modules and their validity envelopes")
    o = p.parse_args(argv)
    try:
        if o.cmd == "modules":
            for m in REGISTRY.values():
                print(f"{m.id:26s} {m.version:7s} {m.maturity:13s} {m.envelope}")
            return 0
        if o.cmd == "train":
            from .training.command import train
            r = train(o.output, seed=o.seed, low_memory=o.low_memory, short=o.short)
            print(f"{r['status']}: " + (f"error score {r['change_pct']:+.1f}% against no closure on {r['events']} unseen events" if "change_pct" in r else ""))
            return 0
        if o.cmd == "app":
            from .app.main import main as app
            return app(["--no-window"] if o.no_window else [])
        if o.cmd == "web":
            from .website import run as web
            return web(o)
        if o.cmd == "doctor":
            from .app import planner, probe
            from .app.selftest import run_selftest
            p = run_selftest(lambda t: print(f"  {t} ..."))
            for f in planner.features(p, probe.live()):
                print(f"[{f['state']:7s}] {f['title']}: {f['why']}" + (f" {f['fix']}" if f["fix"] else ""))
            return 0
        cfg = config.load(o.config)
        if o.cmd == "run":
            extra = {}
            if o.app:
                flag = Path(o.output) / "STOP"
                flag.unlink(missing_ok=True)
                extra = dict(preview=True, should_stop=flag.exists, checkpoint_wall_s=120.0)
            man = run(cfg, o.output, o.restart, **extra)
            print(f"{man['status']}: {man['wall_seconds']:.1f} s wall, {man['cell_steps_per_second']:.3g} cell-steps/s")
        elif o.cmd == "check":
            model, s, mods, _ = build(cfg)
            m = check(model.core, s, cfg.time.dt, "initialisation")
            print("modules:", ", ".join(x.id for x in mods) or "core.dynamics")
            print(f"Courant {m['courant']:.2f}, acoustic Courant {m['acoustic_courant']:.2f}; initial state is physical")
        else:
            for k, v in benchmark(cfg, o.steps, torch.device(o.device) if o.device else None).items():
                print(f"{k:24s} {v:.4g}" if isinstance(v, float) else f"{k:24s} {v}")
        return 0
    except (config.ConfigError, CompatibilityError, ModelFailure, FileNotFoundError, ValueError) as e:
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
