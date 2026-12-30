"""Run orchestration: preflight, time loop, monitoring, output, restart."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch

from . import io
from .cases import CASES
from .config import ConfigError, ExperimentConfig, from_dict
from .diagnostics import ModelFailure, budgets, check
from .dynamics import Dycore, DynamicsOptions
from .grid import Grid
from .registry import resolve
from .state import State


def pick_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"      # the desktop app chooses from its self-test instead
    dev = torch.device(name)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise ConfigError("compute.device is cuda but no CUDA device is visible")
    return dev


class Model:
    """Dynamical core plus the active physics modules.

    The closure is evaluated when ``step % closure_interval == 0`` and its tendencies are held in between.
    """

    def __init__(self, core: Dycore, closure=None, microphysics=None, closure_interval: int = 1):
        self.core, self.closure, self.micro = core, closure, microphysics
        self.interval, self._held = closure_interval, None

    def step(self, s: State, dt: float) -> State:
        if self.closure is not None and (self._held is None or s.step % self.interval == 0):
            self._held = self.closure(self.core.primitives(s), self.core.g, self.core.base)
        s = self.core.step(s, dt, self._held)
        if self.micro is not None:
            s = self.micro(s, self.core.g, self.core.base, dt)
        return s


def build(cfg: ExperimentConfig, device=None):
    """Configuration -> (Model, initial State, resolved modules, scalar names)."""
    dtype = getattr(torch, cfg.compute.dtype)
    device = device or pick_device(cfg.compute.device)
    gc = cfg.grid
    grid = Grid.uniform(gc.nx, gc.ny, gc.nz, gc.lx, gc.ly, gc.lz, device=device, dtype=dtype)
    mods = resolve(list(cfg.modules), precision=cfg.compute.dtype, is_2d=grid.is_2d)
    if cfg.case not in CASES:
        raise ConfigError(f"unknown case {cfg.case!r}; available: {sorted(CASES)}")
    try:
        base, state = CASES[cfg.case](grid, **cfg.case_options)
    except TypeError as e:
        raise ConfigError(f"case_options for {cfg.case}: {e}") from None
    species = [q for m in mods for q in m.species]
    if state.Q.shape[1] != len(species):
        raise ConfigError(f"case {cfg.case!r} carries {state.Q.shape[1]} water species but the active modules need "
                          f"{len(species)} {species}; add or remove a microphysics module")
    n = cfg.numerics
    opts = {k: v for k, v in vars(n).items() if k != "closure_interval"}
    core = Dycore(grid, base, DynamicsOptions(**opts, n_water=len(species)))
    made = {}
    for m in mods:
        if m.slot == "core":
            continue
        try:
            made[m.slot] = m.factory(**(cfg.modules.get(m.id) or {}))
        except TypeError as e:
            raise ConfigError(f"options for {m.id}: {e}") from None
    clo = made.get("turbulence")
    if isinstance(clo, torch.nn.Module):
        clo = clo.to(device=device, dtype=dtype).requires_grad_(False)
    return Model(core, clo, made.get("microphysics"), n.closure_interval), state, mods, species


class Stopped(Exception):
    """Raised inside the loop when the caller asks for a clean stop."""


def _is_out_of_memory(e: BaseException) -> bool:
    t = str(e).lower()
    return isinstance(e, (torch.cuda.OutOfMemoryError, MemoryError)) or "out of memory" in t or "not enough memory" in t \
        or "can't allocate memory" in t


def _write_json(path: Path, obj):
    """Replace a small status file in one move, so that a reader never sees half of it."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    for _ in range(20):
        try:
            tmp.replace(path)
            return
        except PermissionError:                          # Windows: another program has the old file open
            time.sleep(0.05)


def run(cfg: ExperimentConfig, outdir, restart=None, log=print, *, should_stop=None, preview=False,
        checkpoint_wall_s: float = 0.0) -> dict:
    """Run an experiment and return the manifest. Raises ModelFailure with a diagnosis if it goes wrong.

    ``should_stop``: called every step; when true the run saves ``restart_latest.pt`` and returns with status
    "stopped". ``restart``: a checkpoint. If it lies in ``outdir`` the run is resumed in place and its output
    is continued, otherwise a new output starts from it. ``checkpoint_wall_s``: refresh ``restart_latest.pt``
    this often in wall time, so that a power cut costs minutes and not the run. ``preview``: also write small
    picture frames and a progress file, for the desktop app.
    """
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    if cfg.compute.threads:
        torch.set_num_threads(cfg.compute.threads)
    torch.manual_seed(cfg.seed)
    in_place = restart is not None and Path(restart).resolve().parent == out.resolve()
    before = json.loads((out / "manifest.json").read_text()) if in_place and (out / "manifest.json").exists() else {}
    man = {"status": "running", "config": cfg.to_dict()}
    wall = time.perf_counter()
    s = core = writer = None
    start = 0
    try:
        model, s, mods, species = build(cfg)
        core, t = model.core, cfg.time
        device = core.g.device
        if restart:
            s, old = io.load_checkpoint(restart, device)
            same = lambda c: {k: v for k, v in c.items() if k not in ("time", "compute")}
            if same(old) != same(cfg.to_dict()) or old["time"]["dt"] != t.dt or old["compute"]["dtype"] != cfg.compute.dtype:
                raise ConfigError("checkpoint was written by a different configuration; restart refused")
        man = io.manifest(cfg.to_dict(), mods, device,
                          {"restart_from": str(restart) if restart else None, "status": "running",
                           "resumed": before.get("resumed", 0) + 1 if in_place else 0})
        b0 = before.get("budgets_initial") or budgets(core, s)
        man["budgets_initial"] = b0
        _write_json(out / "manifest.json", man)          # provenance exists before the first step
        every = lambda x: round(x / t.dt) if x else 0
        n_end, n_out, n_mon, n_chk = map(every, (t.duration, t.output_interval, t.monitor_interval, t.checkpoint_interval))
        writer = io.NetCDFWriter(out / "output.nc", core, species, {"title": cfg.name, "case": cfg.case,
                                                                    "config_sha256": man["config_sha256"]}, append=in_place)
        frames = None
        if preview:
            from .preview import FrameWriter
            frames = FrameWriter(out / "frames", cfg.case, core, species)
        monfile = out / "monitor.jsonl"
        if in_place and monfile.exists():                # forget records later than the checkpoint
            keep = [l for l in monfile.read_text().splitlines() if l and json.loads(l)["step"] <= s.step]
            monfile.write_text("".join(l + "\n" for l in keep))
        start = s.step
        latest = lambda: io.save_checkpoint(out / "restart_latest.pt", s, cfg.to_dict())
        beat = saved = time.perf_counter()

        def progress(force=False):
            nonlocal beat
            now = time.perf_counter()
            if preview and (force or now - beat > 1.0):
                beat = now
                _write_json(out / "progress.json", {"step": s.step, "steps": n_end, "time": s.time, "start_step": start,
                                                    "wall_s": now - wall, "pid": os.getpid(), "stamp": time.time()})

        with torch.no_grad(), open(monfile, "a" if restart else "w") as mon:
            check(core, s, t.dt, "initialisation")
            if not in_place:
                writer.write(s)
                if frames:
                    frames.write(s)
            progress(True)
            while s.step < n_end:
                if s.step % model.interval == 0:         # only here is a restart exact with a held closure
                    if should_stop is not None and should_stop():
                        latest()
                        raise Stopped
                    if checkpoint_wall_s and time.perf_counter() - saved > checkpoint_wall_s:
                        latest()
                        saved = time.perf_counter()
                s = model.step(s, t.dt)
                k = s.step
                s.time = k * t.dt                        # avoids accumulated rounding in time
                if k % n_mon == 0 or k == n_end:
                    m = check(core, s, t.dt, "time step")
                    b = budgets(core, s)
                    m["wall_s"] = time.perf_counter() - wall
                    m["budgets"] = b
                    if getattr(model.closure, "out_of_range", None) is not None:
                        m["closure_out_of_range"] = float(model.closure.out_of_range)
                    mon.write(json.dumps(m) + "\n")
                    mon.flush()
                    log(f"t={s.time:8.1f} s  Cr={m['courant']:.2f}  |u|={m['u_max']:6.2f}  w={m['w_min']:7.2f}..{m['w_max']:6.2f}"
                        f"  dM/M={b['dry_mass'] / b0['dry_mass'] - 1:+.1e}  {m['wall_s']:.0f}s")
                if k % n_out == 0:
                    writer.write(s)
                    if frames:
                        frames.write(s)
                if (n_chk and k % n_chk == 0) or k == n_end:
                    io.save_checkpoint(out / f"restart_{k:07d}.pt", s, cfg.to_dict())
                progress()
        man["status"] = "completed"
        man["budgets_final"] = budgets(core, s)
    except Stopped:
        man["status"] = "stopped"
    except BaseException as e:
        man["status"], man["failure"] = "failed", f"{type(e).__name__}: {e}" if not isinstance(e, ModelFailure) else str(e)
        if _is_out_of_memory(e):
            man["failure_kind"], man["failure"] = "out_of_memory", "The computer ran out of memory for this grid. Choose a coarser one."
        elif isinstance(e, ModelFailure):
            man["failure_kind"] = "unstable"
        elif isinstance(e, KeyboardInterrupt):
            man["failure_kind"], man["failure"] = "interrupted", "Interrupted from the keyboard."
        raise
    finally:
        if writer is not None:
            writer.close()
        wall = time.perf_counter() - wall
        man["wall_seconds"] = before.get("wall_seconds", 0.0) + wall
        if core is not None:
            cells = core.g.nx * core.g.ny * core.g.nz
            man["cell_steps_per_second"] = cells * (s.step - start) / max(wall, 1e-9)
        if man["status"] == "completed":
            (out / "restart_latest.pt").unlink(missing_ok=True)
            man["output_sha256"] = io.sha256(out / "output.nc")
        _write_json(out / "manifest.json", man)
    return man
