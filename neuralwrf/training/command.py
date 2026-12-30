"""``neuralwrf train``: reference runs, coupled training, and a score on events never used before."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from ..closures import ConstantK, NeuralMixedClosure
from ..closures.neural import closure_features
from ..dynamics import Dycore
from ..simulation import _write_json
from .density_currents import Problem, make_dataset, sample_cases
from .fit import evaluate, fit, scales

SCHEDULE = [(4, 80, 3e-3), (8, 60, 1.5e-3), (15, 30, 5e-4)]
INTERVAL = 4                                   # closure call interval used for the score


def record_envelope(model, data, prob):
    """Store the range of every network input met in training."""
    g, x = prob.grid(True), []
    for it in range(data.truth["U"].shape[0]):
        pr = Dycore(g, data.base).primitives(data.state(it, torch.arange(data.n)))
        f = closure_features(pr, g, data.base)[0]
        x.append(f.reshape(-1, f.shape[-1]))
    x = torch.cat(x)
    model.set_envelope(x.min(0).values, x.max(0).values)


class _Stop(Exception):
    pass


def train(output, seed=0, low_memory=False, short=False) -> dict:
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    flag = out / "STOP"
    flag.unlink(missing_ok=True)
    prob = Problem(duration=120.0) if short else Problem()
    schedule = [(2, 2, 3e-3)] if short else SCHEDULE
    n = dict(train=2, val=1, test=2) if short else dict(train=16, val=6, test=8)
    # share of the total time: reference runs, training, scoring
    share = dict(train=0.10, val=0.03, test=0.05, fit=0.81, score=0.01)
    t0, done = time.time(), 0.0
    status = dict(status="running", kind="train", seed=seed, low_memory=low_memory, history=[])
    beat = 0.0

    def progress(fraction, stage, force=False):
        nonlocal beat
        if flag.exists() and stage != "training":
            raise _Stop
        if force or time.time() - beat > 1:
            beat = time.time()
            _write_json(out / "progress.json", {"fraction": min(1.0, fraction), "stage": stage, "wall_s": time.time() - t0,
                                                "pid": os.getpid(), "stamp": time.time()})
    save = lambda: _write_json(out / "manifest.json", status)
    save()
    try:
        sets = {}
        for name, m in n.items():
            sets[name] = make_dataset(sample_cases(m, 1000 * (seed + 1) + ord(name[1])), prob,
                                      on_step=lambda k, tot, a=done, w=share[name]: progress(a + w * k / tot, "making reference runs"))
            done += share[name]
        torch.manual_seed(seed)
        model = NeuralMixedClosure(background_K=prob.viscosity)
        # an iteration costs about as much as its rollout is long
        work, total = [r for r, k, _ in schedule for _ in range(k)], sum(r * k for r, k, _ in schedule)

        def on_step(it, hist):
            status["history"] = hist
            if hist and len(hist) != on_step.saved:
                on_step.saved = len(hist)
                save()
            progress(done + share["fit"] * sum(work[:it]) / total, "training")
            return flag.exists()
        on_step.saved = 0
        hist, best = fit(model, sets["train"], sets["val"], prob, schedule=schedule, batch=2 if short else 8, seed=seed,
                         remat=low_memory, log=lambda t: print(t, flush=True), on_step=on_step)
        stopped = flag.exists()
        flag.unlink(missing_ok=True)
        record_envelope(model, sets["train"], prob)
        progress(0.99, "scoring on unseen events", True)
        sc = scales(sets["train"])
        score = lambda c: ((evaluate(c, sets["test"], prob, INTERVAL)[0] / sc) ** 2).mean((0, 2)).numpy()
        none, mine, v1 = score(ConstantK(prob.viscosity, True)), score(model), score(NeuralMixedClosure.load())
        result = dict(change_pct=float(100 * (mine.mean() / none.mean() - 1)), shipped_change_pct=float(100 * (v1.mean() / none.mean() - 1)),
                      events=len(none), events_improved=int((mine < none).sum()), best_val=best, stopped_early=stopped)
        if not np.isfinite(result["change_pct"]):
            raise RuntimeError("the trained scheme became unstable on unseen events; it was not kept")
        model.save(out / "closure.pt", dict(kind="neural", seed=seed, history=hist, **result))
        status.update(result, status="completed", history=hist)
    except _Stop:
        status["status"] = "stopped"
    except BaseException as e:
        status.update(status="failed", failure=f"{type(e).__name__}: {e}")
        raise
    finally:
        status["wall_seconds"] = time.time() - t0
        save()
    progress(1.0, status["status"], True)
    return status
