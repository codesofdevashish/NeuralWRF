"""Budgets, stability indicators and fail-fast checks."""
from __future__ import annotations

import math

import torch

from .constants import CV, G, GAMMA, KAPPA, LV, P0, RD, RV_RD
from .dynamics import Dycore
from .state import State


class ModelFailure(RuntimeError):
    """Raised at the first non-physical value, naming variable, cell and time."""


def budgets(core: Dycore, s: State) -> dict:
    """Domain integrals in float64. Mass/heat/water are conserved by the discrete equations; energy is only monitored."""
    g, b = core.g, core.base
    d = lambda t: (t.cpu() if t.device.type == "mps" else t).double()      # Apple GPUs have no float64
    area = g.dx * g.dy
    vol = d(g.dz) * area
    tot = lambda f: float((f * vol).sum())
    rho = d(b.rho_d) + d(s.rho_p)
    n = core.opt.n_water
    Q = d(s.Q[:, :n])
    zc = torch.as_tensor(g.zc, dtype=torch.float64, device=rho.device).reshape(-1, 1, 1)
    p = P0 * (RD * (d(b.Th) + d(s.Th_p)) / P0) ** GAMMA
    pr = core.primitives(s)
    u = d(0.5 * (pr["u"] ** 2 + pr["u"].roll(-1, -1) ** 2))
    v = d(pr["v"] ** 2) if g.is_2d else d(0.5 * (pr["v"] ** 2 + pr["v"].roll(-1, -2) ** 2))
    w = d(0.5 * (pr["w"][:, 1:] ** 2 + pr["w"][:, :-1] ** 2))
    rhom = rho + Q.sum(1)
    T = p / (RD * rho + RD * RV_RD * (Q[:, 0] if n else 0.0))
    out = dict(
        dry_mass=tot(d(b.rho_d) * torch.ones_like(rho)) + tot(d(s.rho_p)),
        heat=tot(d(b.Th) * torch.ones_like(rho)) + tot(d(s.Th_p)),
        x_momentum=tot(d(s.U)), y_momentum=tot(d(s.V)),
        kinetic_energy=tot(0.5 * rhom * (u + v + w)),
        total_energy=tot(0.5 * rhom * (u + v + w) + rhom * G * zc + CV * rho * T + (LV * Q[:, 0] if n else 0.0)),
        surface_rain=float(d(s.rain).sum() * area),
    )
    out["water"] = tot(Q.sum(1)) if n else 0.0
    out["water_plus_rain"] = out["water"] + out["surface_rain"]
    if s.Q.shape[1] > n:
        out["tracer"] = tot(d(s.Q[:, n:]).sum(1))
    return out


def monitor(core: Dycore, s: State, dt: float) -> dict:
    """Stability numbers and extrema for the run log."""
    g, o = core.g, core.opt
    pr = core.primitives(s)
    p = core.pressure(s)
    cr = pr["u"].abs() / g.dx + pr["w"][:, 1:].abs() / g.dz
    if not g.is_2d:
        cr = cr + pr["v"].abs() / g.dy
    c = math.sqrt(GAMMA * float((p / pr["rho"]).max()))
    k = math.sqrt(1 / g.dx ** 2 + (0 if g.is_2d else 1 / g.dy ** 2))
    q = pr["q"]
    return dict(time=s.time, step=s.step, courant=float(cr.max()) * dt,
                acoustic_courant=c * k * dt / o.acoustic_substeps,
                u_max=float(pr["u"].abs().max()), v_max=float(pr["v"].abs().max()),
                w_max=float(pr["w"].max()), w_min=float(pr["w"].min()),
                theta_p_min=float(pr["thm_p"].min()), theta_p_max=float(pr["thm_p"].max()),
                rho_min=float(pr["rho"].min()), p_min=float(p.min()),
                q_min=float(q.min()) if q.numel() else 0.0, rain_max=float(s.rain.max()))


LIMITS = {"courant": 1.6, "acoustic_courant": 1.0}


def check(core: Dycore, s: State, dt: float, component: str) -> dict:
    """Raise ModelFailure at the first bad value; never clip."""
    for n, t in s.tensors().items():
        bad = ~torch.isfinite(t)
        if bad.any():
            idx = tuple(int(i) for i in bad.nonzero()[0])
            raise ModelFailure(f"{n} is not finite at index {idx} (batch, [species,] z, y, x), t={s.time:.3f} s, "
                               f"step {s.step}, after {component}")
    rho, th = core.base.rho_d + s.rho_p, core.base.Th + s.Th_p
    for n, t in (("rho_d", rho), ("rho_d*theta_m", th)):
        if float(t.min()) <= 0:
            idx = tuple(int(i) for i in (t <= 0).nonzero()[0])
            raise ModelFailure(f"{n} is not positive at index {idx}, t={s.time:.3f} s, after {component}")
    m = monitor(core, s, dt)
    for n, lim in LIMITS.items():
        if m[n] > lim:
            hint = "reduce dt" if n == "courant" else "raise acoustic_substeps or reduce dt"
            raise ModelFailure(f"{n}={m[n]:.2f} exceeds the stability limit {lim} at t={s.time:.3f} s; {hint}")
    return m
