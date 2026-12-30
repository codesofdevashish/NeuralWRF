"""Runs as folders on disk. The folder is the truth: the app can be closed and opened at any time."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import yaml

from . import planner
from .paths import runs_dir
from .probe import _QUIET

ID = re.compile(r"^[A-Za-z0-9_\-]{1,80}$")


def _read(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


class Jobs:
    """At most one calculation at a time; it owns the machine's memory and that is what estimates assume."""

    def __init__(self, on_finish=lambda folder: None):
        self.proc, self.active, self.lock, self.on_finish = None, None, threading.RLock(), on_finish

    # ---------------------------------------------------------------- folders
    def folder(self, run_id: str) -> Path:
        if not ID.match(run_id or ""):
            raise KeyError("no such run")
        d = runs_dir() / run_id
        if not d.is_dir():
            raise KeyError("no such run")
        return d

    def list(self) -> list[dict]:
        out = [self.summary(d) for d in runs_dir().iterdir() if d.is_dir() and (d / "app.json").exists()]
        return sorted(out, key=lambda r: r["created"], reverse=True)

    def _alive(self, d: Path) -> bool:
        if self.active == d.name and self.proc is not None and self.proc.poll() is None:
            return True
        p = _read(d / "progress.json") or {}             # started by an earlier session of the app
        try:
            return "pid" in p and any(d.name in a for a in psutil.Process(p["pid"]).cmdline())
        except (psutil.Error, OSError):
            return False

    def summary(self, d: Path) -> dict:
        a, m = _read(d / "app.json", {}), _read(d / "manifest.json", {})
        status, alive = m.get("status", "starting"), self._alive(d)
        if status in ("running", "starting") and not alive:
            status = "interrupted"
            m.setdefault("failure", self._last_error(d))
        if alive and (d / "STOP").exists():
            status = "stopping"
        r = dict(id=d.name, status=status, failure=m.get("failure"), failure_kind=m.get("failure_kind"),
                 wall_seconds=m.get("wall_seconds"), can_resume=a.get("kind") == "run" and status in ("stopped", "interrupted")
                 and (d / "restart_latest.pt").exists(), **a)
        if a.get("kind") == "train":
            r["result"] = {k: m[k] for k in ("change_pct", "shipped_change_pct", "events", "events_improved", "history", "stopped_early") if k in m}
        if alive:
            r["progress"] = self._progress(d, a)
        return r

    @staticmethod
    def _progress(d, a):
        p = _read(d / "progress.json")
        if not p or p.get("stamp", 0) < a.get("launched", 0):
            return dict(fraction=0.0, stage="starting")
        if a.get("kind") == "train":
            f = p["fraction"]
            return dict(fraction=f, stage=p["stage"], left=p["wall_s"] * (1 - f) / f if f > 0.01 else None)
        done, total = p["step"], p["steps"]
        fresh = done - p["start_step"]
        left = (total - done) * p["wall_s"] / fresh if fresh > 5 else None
        return dict(fraction=done / total, stage="running", time=p["time"], left=left)

    @staticmethod
    def _last_error(d):
        try:
            lines = [l for l in (d / "log.txt").read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
            return f"It ended without finishing. Last message: {lines[-1][:300]}" if lines else "It ended without finishing."
        except OSError:
            return "It ended without finishing."

    def running(self):
        for d in runs_dir().iterdir():
            if d.is_dir() and (d / "app.json").exists() and _read(d / "manifest.json", {}).get("status", "running") == "running" and self._alive(d):
                return d.name
        return None

    def _settle(self, d: Path):
        """A finished calculation needs a moment to close its files; wait for that, not for a running one."""
        end = time.time() + 15
        while self._alive(d) and time.time() < end and _read(d / "manifest.json", {}).get("status", "running") != "running":
            time.sleep(0.1)

    # ---------------------------------------------------------------- actions
    def _launch(self, d: Path, args: list[str], meta: dict):
        with self.lock:
            if self.running():
                raise RuntimeError("Another calculation is running. Wait for it or stop it first.")
            (d / "STOP").unlink(missing_ok=True)
            meta["launched"] = time.time()
            (d / "app.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
            # a new session, so that closing the window does not end the calculation
            how = {"start_new_session": True} if sys.platform != "win32" else {"creationflags": _QUIET["creationflags"] | 0x00000200}
            with open(d / "log.txt", "a", encoding="utf-8") as log:
                self.proc = subprocess.Popen([sys.executable, "-u", "-m", "neuralwrf.cli", *args], stdout=log, stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL, cwd=d, **how)
            self.active = d.name
            threading.Thread(target=self._wait, args=(self.proc, d), daemon=True).start()

    def _wait(self, proc, d):
        proc.wait()
        self.on_finish(d)

    def _new_folder(self, stem):
        base = f"{time.strftime('%Y%m%d-%H%M%S')}_{stem}"
        for i in range(100):
            d = runs_dir() / (base if i == 0 else f"{base}-{i}")
            try:
                d.mkdir()
                return d
            except FileExistsError:
                continue
        raise RuntimeError("could not make a folder for this run")

    def start_run(self, cfg: dict, experiment: str, spacing: float, params: dict, neural: bool, predicted: float) -> str:
        d = self._new_folder(cfg["name"])
        (d / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        meta = dict(kind="run", created=time.time(), experiment=experiment, title=planner.EXPERIMENTS[experiment]["title"], spacing=spacing,
                    params=params, neural=neural, device=cfg["compute"]["device"], duration=cfg["time"]["duration"], predicted=predicted)
        try:
            self._launch(d, ["run", "config.yaml", "-o", str(d), "--app"], meta)
        except Exception:
            shutil.rmtree(d, ignore_errors=True)
            raise
        return d.name

    def start_training(self, mode: str, seed: int, predicted: float) -> str:
        d = self._new_folder(f"training_seed{seed}")
        meta = dict(kind="train", created=time.time(), title="Turbulence training", seed=seed, mode=mode, predicted=predicted)
        try:
            self._launch(d, ["train", str(d), "--seed", str(seed), *(["--low-memory"] if mode == "low" else [])], meta)
        except Exception:
            shutil.rmtree(d, ignore_errors=True)
            raise
        return d.name

    def resume(self, run_id: str):
        d = self.folder(run_id)
        self._settle(d)
        if not self.summary(d)["can_resume"]:
            raise RuntimeError("This run cannot be resumed.")
        self._launch(d, ["run", "config.yaml", "-o", str(d), "--app", "--restart", str(d / "restart_latest.pt")],
                     {**_read(d / "app.json"), "resumed": True})

    def stop(self, run_id: str):
        d = self.folder(run_id)
        if not self._alive(d):
            raise RuntimeError("This run is not running.")
        (d / "STOP").touch()

    def delete(self, run_id: str):
        d = self.folder(run_id)
        self._settle(d)
        if self._alive(d):
            raise RuntimeError("Stop the run before deleting it.")
        shutil.rmtree(d)

    # ---------------------------------------------------------------- results
    def series(self, run_id: str) -> dict:
        out = {k: [] for k in ("time", "w_max", "w_min", "courant", "rain_max", "theta_p_min", "mass", "water")}
        first = _read(self.folder(run_id) / "manifest.json", {}).get("budgets_initial")
        try:
            lines = (self.folder(run_id) / "monitor.jsonl").read_text().splitlines()
        except OSError:
            lines = []
        for l in lines:
            try:
                m = json.loads(l)
            except ValueError:                           # the last line may be half written
                continue
            for k in ("time", "w_max", "w_min", "courant", "rain_max", "theta_p_min"):
                out[k].append(m[k])
            b = m["budgets"]
            out["mass"].append(b["dry_mass"] / first["dry_mass"] - 1 if first else 0.0)
            out["water"].append(b["water_plus_rain"] / first["water_plus_rain"] - 1 if first and first["water_plus_rain"] else 0.0)
        return out

    def frames(self, run_id: str) -> dict:
        d = self.folder(run_id) / "frames"
        meta = _read(d / "meta.json")
        if not meta:
            return dict(panels=[], frames=[])
        rows = []
        try:
            for l in (d / "index.jsonl").read_text().splitlines():
                try:
                    rows.append(json.loads(l))
                except ValueError:
                    pass
        except OSError:
            pass
        ranges = {p["name"]: [min((r["range"][p["name"]][0] for r in rows), default=0.0),
                              max((r["range"][p["name"]][1] for r in rows), default=1.0)] for p in meta["panels"]}
        return dict(**meta, frames=[{k: r[k] for k in r if k not in ("file", "range")} for r in rows], ranges=ranges)

    def frame(self, run_id: str, step: int) -> dict:
        import base64

        import numpy as np
        f = self.folder(run_id) / "frames" / f"{int(step):08d}.npz"
        out = {}
        with np.load(f) as z:
            for k in z.files:
                a = np.nan_to_num(z[k].astype(np.float32))
                out[k] = dict(ny=a.shape[0], nx=a.shape[1], data=base64.b64encode(a.astype("<f4").tobytes()).decode())
        return out
