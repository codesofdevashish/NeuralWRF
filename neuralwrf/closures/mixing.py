"""Flux-form subgrid mixing.

A closure never returns a state increment. It returns *coefficients*, and this
module turns them into face fluxes whose divergence is applied to the solver.
Total mass, momentum, heat and scalar content are therefore conserved for any
coefficient values, including those of an untrained network.

    tau_ij = rho Km (d_i u_j + d_j u_i - 2/3 delta_ij div u)  -  rho Cm Dk^2 d_k u_i d_k u_j
    H_j    = rho Kh  d_j theta                                -  rho Ch Dk^2 d_k u_j d_k theta

The first terms are down-gradient. The second are the tensor-diffusivity
(nonlinear gradient) terms: the leading term of the exact subgrid flux for a
smooth filter, able to move energy up-scale. Cm = Ch = 0 recovers a standard
eddy-viscosity closure.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from .. import operators as op
from ..dynamics import Tendencies
from ..grid import Grid
from ..operators import X, Y
from ..state import BaseState


@dataclass
class Coefficients:
    """All at cell centres, shape (B, nz, ny, nx)."""
    Km: torch.Tensor                       # [m2 s-1], >= 0
    Kh: torch.Tensor                       # [m2 s-1], >= 0
    Cm: Optional[torch.Tensor] = None      # [1]
    Ch: Optional[torch.Tensor] = None      # [1]
    full_stress: bool = True               # False: tau_ij = rho Km d_j u_i (Straka et al. 1993)
    relative_to_base_wind: bool = False    # True: the environmental wind profile is not mixed


def _dz_centre(f, g: Grid):
    """Centred vertical derivative at centres; one-sided in the end layers."""
    d = (f[..., 1:, :, :] - f[..., :-1, :, :]) / g.dzf
    return torch.cat([d[..., :1, :, :], 0.5 * (d[..., 1:, :, :] + d[..., :-1, :, :]), d[..., -1:, :, :]], -3)


def _dx_centre(f, ax, d):
    return (f.roll(-1, ax) - f.roll(1, ax)) / (2 * d)


def resolved_gradients(pr, g: Grid, theta):
    """grad[i][k] = d u_i / d x_k and gth[k] = d theta / d x_k, all at centres."""
    uc = 0.5 * (pr["u"] + pr["u"].roll(-1, X))
    vc = pr["v"] if g.is_2d else 0.5 * (pr["v"] + pr["v"].roll(-1, Y))
    w = pr["w"]
    wc = 0.5 * (w[:, 1:] + w[:, :-1])
    zero = torch.zeros_like(uc)
    ddy = (lambda f: zero) if g.is_2d else (lambda f: _dx_centre(f, Y, g.dy))
    grad = [
        [op.right_diff(pr["u"], X, g.dx), ddy(uc), _dz_centre(uc, g)],
        [_dx_centre(vc, X, g.dx), zero if g.is_2d else op.right_diff(pr["v"], Y, g.dy), _dz_centre(vc, g)],
        [_dx_centre(wc, X, g.dx), ddy(wc), (w[:, 1:] - w[:, :-1]) / g.dz],
    ]
    gth = [_dx_centre(theta, X, g.dx), ddy(theta), _dz_centre(theta, g)]
    return grad, gth


def strain_invariants(grad):
    """|S|^2 = 2 S_ij S_ij and |omega|^2 at centres [s-2]."""
    S2, W2 = 0.0, 0.0
    for i in range(3):
        S2 = S2 + 2 * grad[i][i] ** 2
        for j in range(i + 1, 3):
            S2 = S2 + (grad[i][j] + grad[j][i]) ** 2
            W2 = W2 + (grad[i][j] - grad[j][i]) ** 2
    return S2, W2


def mixing_tendencies(pr, c: Coefficients, g: Grid, base: BaseState, grads=None) -> Tendencies:
    rho, u, v, w = pr["rho"], pr["u"], pr["v"], pr["w"]
    if c.relative_to_base_wind:
        u, v = u - base.u, v - base.v
    zf = lambda f: op.z_face_mean(f, g.w_up, g.w_dn)
    ddz = lambda f: (f[..., 1:, :, :] - f[..., :-1, :, :]) / g.dzf
    rKm, rKh = rho * c.Km, rho * c.Kh
    s = 1.0 if c.full_stress else 0.0

    dudx = op.right_diff(u, X, g.dx)
    dwdz = (w[:, 1:] - w[:, :-1]) / g.dz
    dvdy = torch.zeros_like(dudx) if g.is_2d else op.right_diff(v, Y, g.dy)
    div = s * (2.0 / 3.0) * (dudx + dvdy + dwdz)
    t11 = rKm * ((1 + s) * dudx - div)
    t33 = rKm * ((1 + s) * dwdz - div)
    Kx, Kz = op.left_mean(rKm, X), zf(rKm)
    Kxz = zf(Kx)
    dudz, dwdx = ddz(u), op.left_diff(w[:, 1:-1], X, g.dx)
    t13_u, t13_w = Kxz * (dudz + s * dwdx), Kxz * (dwdx + s * dudz)
    if g.is_2d:                                                  # v is a scalar-like field at centres
        t12_v, t23_v = Kx * op.left_diff(v, X, g.dx), Kz * ddz(v)
    else:
        Ky = op.left_mean(rKm, Y)
        Kxy, Kyz = op.left_mean(Kx, Y), zf(Ky)
        dudy, dvdx = op.left_diff(u, Y, g.dy), op.left_diff(v, X, g.dx)
        dvdz, dwdy = ddz(v), op.left_diff(w[:, 1:-1], Y, g.dy)
        t12_u, t12_v = Kxy * (dudy + s * dvdx), Kxy * (dvdx + s * dudy)
        t23_v, t23_w = Kyz * (dvdz + s * dwdy), Kyz * (dwdy + s * dvdz)
        t22 = rKm * ((1 + s) * dvdy - div)

    # heat: diffuse the departure from the base profile so that a resting atmosphere stays at rest
    th = pr["thm_p"]
    Hx = op.left_mean(rKh, X) * op.left_diff(th, X, g.dx)
    Hy = None if g.is_2d else op.left_mean(rKh, Y) * op.left_diff(th, Y, g.dy)
    Hz = zf(rKh) * ddz(th)

    if c.Cm is not None:
        if grads is None:
            grads = resolved_gradients(pr, g, th)
        grad, gth = grads
        d2 = [g.dx ** 2, g.dy ** 2, g.dz ** 2]
        ks = (0, 2) if g.is_2d else (0, 1, 2)
        rCm, rCh = rho * c.Cm, rho * c.Ch
        tau = lambda i, j: -rCm * sum(d2[k] * grad[i][k] * grad[j][k] for k in ks)
        hj = lambda j: -rCh * sum(d2[k] * grad[j][k] * gth[k] for k in ks)
        t11, t33 = t11 + tau(0, 0), t33 + tau(2, 2)
        x13 = zf(op.left_mean(tau(0, 2), X))
        t13_u, t13_w = t13_u + x13, t13_w + x13
        Hx, Hz = Hx + op.left_mean(hj(0), X), Hz + zf(hj(2))
        if not g.is_2d:
            t22 = t22 + tau(1, 1)
            x12, x23 = op.left_mean(op.left_mean(tau(0, 1), X), Y), zf(op.left_mean(tau(1, 2), Y))
            t12_u, t12_v, t23_v, t23_w = t12_u + x12, t12_v + x12, t23_v + x23, t23_w + x23
            Hy = Hy + op.left_mean(hj(1), Y)

    FU = op.left_diff(t11, X, g.dx) + op.z_div(t13_u, g.dz)
    FV = op.right_diff(t12_v, X, g.dx) + op.z_div(t23_v, g.dz)
    FW = op.right_diff(t13_w, X, g.dx) + ddz(t33)
    FT = op.right_diff(Hx, X, g.dx) + op.z_div(Hz, g.dz)
    if not g.is_2d:
        FU = FU + op.right_diff(t12_u, Y, g.dy)
        FV = FV + op.left_diff(t22, Y, g.dy)
        FW = FW + op.right_diff(t23_w, Y, g.dy)
        FT = FT + op.right_diff(Hy, Y, g.dy)

    q = pr["q"]
    FQ = None
    if q.shape[1]:                                       # face fluxes, so that the solver's limiter can act on them
        qd = torch.cat([q[:, :1] - base.qv, q[:, 1:]], 1)   # vapour: departure from the base profile (zero if dry)
        k = rKh[:, None]
        FQ = (-op.left_mean(k, X) * op.left_diff(qd, X, g.dx),
              None if g.is_2d else -op.left_mean(k, Y) * op.left_diff(qd, Y, g.dy),
              -zf(k) * ddz(qd))
    return Tendencies(FU, FV, FW, FT, FQ)

