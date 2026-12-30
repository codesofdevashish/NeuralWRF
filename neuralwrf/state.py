"""Prognostic state, hydrostatic base state and the variable registry.

Prognostic variables are the conserved, flux-form quantities of WRF-ARW written
in height coordinates and per unit volume of *dry* air:

    rho_d, rho_d*u, rho_d*v, rho_d*w, rho_d*theta_m, rho_d*q_n

with theta_m = theta (1 + Rv/Rd qv) and mixing ratios per kg of dry air.
Density and rho_d*theta_m are stored as perturbations from a base state that is
in *discrete* hydrostatic balance, so an atmosphere at rest stays at rest and
float32 keeps its digits for the part that matters. Pressure is diagnostic:

    p = p0 (Rd rho_d theta_m / p0)^gamma
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Optional

import numpy as np
import torch

from .constants import CP, G, GAMMA, KAPPA, P0, RD, RV_RD
from .grid import Grid

# name -> (units, grid_location, description); the single source of truth for contracts and output
VARIABLES = {
    "rho_d": ("kg m-3", "centre", "dry air density"),
    "u": ("m s-1", "x_face", "x wind, grid relative"),
    "v": ("m s-1", "y_face", "y wind, grid relative"),
    "w": ("m s-1", "z_face", "vertical wind"),
    "theta": ("K", "centre", "dry potential temperature, reference pressure 1000 hPa"),
    "theta_m": ("K", "centre", "moist potential temperature theta*(1+Rv/Rd*qv)"),
    "p": ("Pa", "centre", "full pressure"),
    "p_pert": ("Pa", "centre", "pressure minus base state"),
    "qv": ("kg kg-1", "centre", "water vapour mixing ratio, per kg dry air"),
    "qc": ("kg kg-1", "centre", "cloud water mixing ratio, per kg dry air"),
    "qr": ("kg kg-1", "centre", "rain water mixing ratio, per kg dry air"),
    "tracer": ("1", "centre", "passive tracer mixing ratio"),
    "Km": ("m2 s-1", "centre", "eddy viscosity"),
    "Kh": ("m2 s-1", "centre", "eddy diffusivity"),
    "rain_accum": ("kg m-2", "surface", "rain through the lower boundary since start; never reset"),
}


@dataclass
class State:
    """One model time level. Tensors have a leading batch dimension."""
    rho_p: torch.Tensor    # rho_d - base        (B, nz, ny, nx)
    U: torch.Tensor        # rho_d u at x faces  (B, nz, ny, nx)
    V: torch.Tensor        # rho_d v at y faces  (B, nz, ny, nx)
    W: torch.Tensor        # rho_d w at z faces  (B, nz+1, ny, nx); zero at both lids
    Th_p: torch.Tensor     # rho_d theta_m - base (B, nz, ny, nx)
    Q: torch.Tensor        # rho_d q             (B, nq, nz, ny, nx)
    rain: torch.Tensor     # accumulated surface rain [kg m-2] (B, ny, nx)
    time: float = 0.0
    step: int = 0

    FIELDS = ("rho_p", "U", "V", "W", "Th_p", "Q", "rain")

    def tensors(self):
        return {n: getattr(self, n) for n in self.FIELDS}

    def map(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> "State":
        return replace(self, **{n: fn(t) for n, t in self.tensors().items()})

    def detach(self):
        return self.map(lambda t: t.detach())

    def to(self, **kw):
        return self.map(lambda t: t.to(**kw))


@dataclass
class BaseState:
    """Horizontally uniform reference column; tensors are (nz,1,1)."""
    p: torch.Tensor
    rho_d: torch.Tensor
    theta_m: torch.Tensor
    Th: torch.Tensor       # rho_d * theta_m
    qv: torch.Tensor
    u: torch.Tensor        # geostrophic / environmental wind used by Coriolis term
    v: torch.Tensor

    @classmethod
    def build(cls, grid: Grid, theta: Callable, p_surface: float = P0,
              rel_hum: Optional[Callable] = None, qv_max: float = 1.0,
              u: Callable = lambda z: 0 * z, v: Callable = lambda z: 0 * z) -> "BaseState":
        """Integrate the *model's own* discrete hydrostatic equation in float64."""
        z, zf = grid.zc, grid.zf
        th = np.asarray(theta(z), float) * np.ones_like(z)
        rh = None if rel_hum is None else np.asarray(rel_hum(z), float) * np.ones_like(z)
        nz = grid.nz
        p, rho, qv = np.zeros(nz), np.zeros(nz), np.zeros(nz)

        def column(pk, k):
            """dry density and vapour implied by pressure at level k"""
            q = 0.0
            if rh is not None:
                T = th[k] * (pk / P0) ** KAPPA
                q = min(rh[k] * saturation_mixing_ratio(pk, T), qv_max)
            thm = th[k] * (1 + RV_RD * q)
            return P0 / (RD * thm) * (pk / P0) ** (1 / GAMMA), q

        for k in range(nz):
            pk = p_surface if k == 0 else p[k - 1]
            for _ in range(200):
                r, q = column(pk, k)
                if k == 0:
                    new = p_surface - G * r * (1 + q) * (z[0] - zf[0])
                else:
                    face = grid.w_up_np[k - 1] * r * (1 + q) + grid.w_dn_np[k - 1] * rho[k - 1] * (1 + qv[k - 1])
                    new = p[k - 1] - G * face * (z[k] - z[k - 1])
                done = abs(new - pk) < 1e-10 * P0 * 1e-3
                pk = new
                if done:
                    break
            p[k] = pk
            rho[k], qv[k] = column(pk, k)
        thm = th * (1 + RV_RD * qv)
        t = lambda a: torch.as_tensor(np.asarray(a, float) * np.ones(nz), dtype=grid.dtype,
                                      device=grid.device).reshape(-1, 1, 1)
        return cls(t(p), t(rho), t(thm), t(rho * thm), t(qv), t(u(z)), t(v(z)))


def saturation_mixing_ratio(p, T):
    """Tetens form used by the Kessler scheme [kg/kg]; p in Pa, T in K."""
    exp = torch.exp if torch.is_tensor(T) else np.exp
    return 380.0 / p * exp(17.27 * (T - 273.0) / (T - 36.0))


def pressure_perturbation(Th_p: torch.Tensor, base: BaseState) -> torch.Tensor:
    """p - p_base from the equation of state, evaluated without cancellation."""
    return base.p * torch.expm1(GAMMA * torch.log1p(Th_p / base.Th))


def exner(p: torch.Tensor) -> torch.Tensor:
    return (p / P0) ** KAPPA


def make_state(grid: Grid, base: BaseState, *, u=None, v=None, w=None, theta_m_p=None, p_p=None,
               q=None, batch: int = 1) -> State:
    """Build a consistent State from primitive perturbations (tensors broadcastable to (B,nz,ny,nx)).

    ``p_p`` defaults to zero, i.e. thermal bubbles are introduced at constant pressure.
    """
    shape = (batch, grid.nz, grid.ny, grid.nx)
    kw = dict(dtype=grid.dtype, device=grid.device)
    full = lambda a: (torch.zeros(shape, **kw) if a is None else
                      torch.as_tensor(a, **kw).expand(shape).clone())
    thp, pp = full(theta_m_p), full(p_p)
    # Th/Th_base = (p/p_base)^(1/gamma); rho = Th/theta_m
    Th_p = base.Th * torch.expm1(torch.log1p(pp / base.p) / GAMMA)
    rho_p = (Th_p - base.rho_d * thp) / (base.theta_m + thp)
    rho = base.rho_d + rho_p
    U = full(u) * 0.5 * (rho + rho.roll(1, -1))
    V = full(v) * 0.5 * (rho + rho.roll(1, -2))
    W = torch.zeros(batch, grid.nz + 1, grid.ny, grid.nx, **kw)
    if w is not None:
        w = torch.as_tensor(w, **kw).expand(batch, grid.nz + 1, grid.ny, grid.nx)
        rf = grid.w_up * rho[:, 1:] + grid.w_dn * rho[:, :-1]
        W[:, 1:-1] = w[:, 1:-1] * rf
    if q is None:
        Q = torch.zeros(batch, 0, grid.nz, grid.ny, grid.nx, **kw)
    else:
        q = torch.as_tensor(q, **kw)
        Q = q.expand(batch, q.shape[-4], *shape[1:]) * rho[:, None]
    return State(rho_p, U, V, W, Th_p, Q, torch.zeros(batch, grid.ny, grid.nx, **kw))
