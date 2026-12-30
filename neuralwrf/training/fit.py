"""Training through the solver with a growing rollout, and free-running evaluation."""
from __future__ import annotations

import time
from dataclasses import replace

import torch
from torch.utils.checkpoint import checkpoint

from ..dynamics import Dycore, DynamicsOptions
from ..simulation import Model
from .density_currents import CaseSet, Problem


def _fields(s, base):
    """theta', u, w used for loss and scores."""
    rho = base.rho_d + s.rho_p
    th = (s.Th_p - base.theta_m * s.rho_p) / rho
    return th, s.U / base.rho_d, s.W[:, 1:-1] / base.rho_d[:, 1:]


def make_model(grid, base, closure, interval=1):
    return Model(Dycore(grid, base, DynamicsOptions(acoustic_substeps=6)), closure, closure_interval=interval)


def rollout(closure, data: CaseSet, prob: Problem, start: int, n_snap: int, idx=None, grid=None,
            remat=False, interval=1):
    """Yield (snapshot index, state, base) from the reference state at ``start``.

    ``remat`` stores only the state at each snapshot and recomputes the steps in between during
    the backward pass: about 40% of the memory and 1.8 times the time at 900 s, with unchanged gradients.
    """
    grid = grid or prob.grid(True)
    idx = torch.arange(data.n) if idx is None else idx
    base = data.sub_base(idx)
    model = make_model(grid, base, closure, interval)
    if remat and interval > 1:
        raise ValueError("rematerialisation needs a closure call at every step")
    s = data.state(start, idx)
    per = round(prob.snapshot / prob.dt_coarse)

    def segment(*t):
        x = replace(s0, **dict(zip(s0.FIELDS, t)))
        for _ in range(per):
            x = model.step(x, prob.dt_coarse)
        return tuple(x.tensors().values())

    s0 = s
    for m in range(1, n_snap + 1):
        t = tuple(s.tensors().values())
        t = checkpoint(segment, *t, use_reentrant=False) if remat else segment(*t)
        s = replace(s, **dict(zip(s.FIELDS, t)), time=s.time + per * prob.dt_coarse, step=s.step + per)
        yield start + m, s, base


def scales(data: CaseSet):
    """Fixed reference magnitudes from the training set only: rms of theta' [K], u and w [m/s]."""
    out = []
    for it in range(1, data.truth["U"].shape[0]):
        f = _fields(data.state(it, torch.arange(data.n)), data.base)
        out.append(torch.stack([(x ** 2).mean() for x in f]))
    return torch.stack(out).mean(0).sqrt()


def snapshot_loss(s, t, base, sc):
    return sum(((a - b) ** 2).mean() / c ** 2 for a, b, c in zip(_fields(s, base), _fields(t, base), sc)) / 3


def evaluate(closure, data: CaseSet, prob: Problem, interval=1):
    """Free run from t=0. Returns RMSE tensors (T, B, 3) for theta' [K], u, w [m/s] and the final states."""
    err = []
    with torch.no_grad():
        for it, s, base in rollout(closure, data, prob, 0, data.truth["U"].shape[0] - 1, interval=interval):
            t = data.state(it, torch.arange(data.n))
            err.append(torch.stack([((a - b) ** 2).mean((1, 2, 3)).sqrt()
                                    for a, b in zip(_fields(s, base), _fields(t, base))], -1))
    return torch.stack(err), s


def fit(closure, train: CaseSet, val: CaseSet, prob: Problem, *, schedule, batch=8, seed=0, clip=1.0, remat=False, log=print, on_step=None):
    """schedule: list of (rollout snapshots, iterations, learning rate). Keeps the weights with best validation score.

    ``on_step(iteration, history)`` runs after every iteration; return True to stop early with the best weights so far.
    """
    gen = torch.Generator().manual_seed(seed)
    sc, grid = scales(train), prob.grid(True)
    nT = train.truth["U"].shape[0]
    hist, best, best_state = [], float("inf"), None

    def score():
        e, _ = evaluate(closure, val, prob)
        return float(((e / sc) ** 2).mean())

    it, t0 = 0, time.time()
    for n_snap, iters, lr in schedule:
        opt = torch.optim.Adam(closure.parameters(), lr=lr)
        for k in range(iters):
            idx = torch.randperm(train.n, generator=gen)[:batch]
            start = int(torch.randint(0, nT - n_snap, (1,), generator=gen))
            loss = 0.0
            for j, s, base in rollout(closure, train, prob, start, n_snap, idx, grid, remat):
                loss = loss + snapshot_loss(s, train.state(j, idx), base, sc) / n_snap
            opt.zero_grad()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(closure.parameters(), clip)
            if torch.isfinite(norm):
                opt.step()
            it += 1
            stop = bool(on_step and on_step(it, hist))
            if (k + 1) % 20 == 0 or k + 1 == iters or stop:
                v = score()
                hist.append(dict(iteration=it, rollout_s=n_snap * prob.snapshot, train=float(loss.detach()), val=v))
                if v < best:
                    best, best_state = v, {a: b.clone() for a, b in closure.state_dict().items()}
                log(f"it {it:4d} rollout {n_snap * prob.snapshot:4.0f} s  train {float(loss.detach()):.4f}  val {v:.4f}  {time.time() - t0:.0f}s")
            if stop:
                closure.load_state_dict(best_state)
                return hist, best
    closure.load_state_dict(best_state)
    return hist, best
