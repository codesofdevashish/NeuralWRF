"""Fully compressible, non-hydrostatic, flux-form dynamical core.

Time integration is the split-explicit third-order Runge-Kutta scheme of
Wicker & Skamarock (2002) with acoustic sub-steps carried as perturbations about
the latest RK level (Klemp, Skamarock & Dudhia 2007): horizontally explicit,
vertically implicit, forward-weighted divergence damping. This is the WRF-ARW
strategy expressed in height coordinates.

Everything is built from differentiable torch operations, so gradients of any
diagnostic with respect to the initial state or closure weights are available.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional, Tuple

import torch

from . import operators as op
from .constants import G, GAMMA, THETA_REF
from .grid import Grid
from .operators import X, Y
from .state import BaseState, State, pressure_perturbation


@dataclass
class Tendencies:
    """Slow tendencies of the conserved variables, frozen over one RK step."""
    U: torch.Tensor
    V: torch.Tensor
    W: torch.Tensor            # interior faces only (B, nz-1, ny, nx)
    Th: torch.Tensor
    Q: Optional[Tuple] = None  # subgrid scalar fluxes at (x, y, z) faces, limited together with advection


@dataclass
class DynamicsOptions:
    acoustic_substeps: int = 6      # per full step in the last RK stage; even
    divergence_damping: float = 0.1 # WRF smdiv
    off_centring: float = 0.1       # WRF epssm
    coriolis_f: float = 0.0         # f-plane parameter [s-1]
    sponge_depth: float = 0.0       # depth of w damping layer below the lid [m]
    sponge_rate: float = 0.2        # maximum damping rate [s-1]
    positive_definite: bool = True  # limiter for water and tracers
    n_water: int = 0                # leading scalars that carry mass (qv, qc, qr, ...)

    def __post_init__(self):
        if self.acoustic_substeps < 2 or self.acoustic_substeps % 2:
            raise ValueError("acoustic_substeps must be an even integer >= 2")


class Dycore:
    def __init__(self, grid: Grid, base: BaseState, options: DynamicsOptions = DynamicsOptions()):
        self.g, self.base, self.opt = grid, base, options
        zf = torch.as_tensor(grid.zf[1:-1], dtype=grid.dtype, device=grid.device).reshape(-1, 1, 1)
        if options.sponge_depth > 0:
            s = ((zf - (grid.zf[-1] - options.sponge_depth)) / options.sponge_depth).clamp(0, 1)
            self.sponge = options.sponge_rate * torch.sin(0.5 * torch.pi * s) ** 2
        else:
            self.sponge = None
        self.qv_base = base.qv if options.n_water > 0 else torch.zeros_like(base.qv)

    # ------------------------------------------------------------------ helpers
    def primitives(self, s: State):
        """u, v, w at their faces plus rho_d, theta_m, q at centres."""
        g = self.g
        rho = self.base.rho_d + s.rho_p
        u = s.U / op.left_mean(rho, X)
        v = s.V if g.is_2d else s.V / op.left_mean(rho, Y)
        if g.is_2d:
            v = s.V / rho
        w = op.pad_lids(s.W[:, 1:-1] / op.z_face_mean(rho, g.w_up, g.w_dn))
        # theta_m = Th/rho written to avoid subtracting large numbers
        thm_p = (s.Th_p - self.base.theta_m * s.rho_p) / rho
        q = s.Q / rho[:, None]
        return dict(rho=rho, u=u, v=v, w=w, thm_p=thm_p, q=q)

    def pressure(self, s: State):
        return self.base.p + pressure_perturbation(s.Th_p, self.base)

    # ------------------------------------------------------------------ advection
    def _advect(self, q, mx, my, mz, *, z_from_w=False):
        """-div(m q). mz lives on interior interfaces of q's own vertical stagger."""
        g = self.g
        out = -op.right_diff(op.left_flux5(q, mx, X), X, g.dx)
        if not g.is_2d:
            out = out - op.right_diff(op.left_flux5(q, my, Y), Y, g.dy)
        if z_from_w:                                    # q on z faces incl. lids, mz at centres
            fz = op.z_flux3(q, mz, 0.5, 0.5)
            return out[:, 1:-1] - (fz[:, 1:] - fz[:, :-1]) / g.dzf
        return out - op.z_div(op.z_flux3(q, mz, g.w_up, g.w_dn), g.dz)

    def mass_divergence(self, U, V, W):
        g = self.g
        d = op.right_diff(U, X, g.dx) + (W[:, 1:] - W[:, :-1]) / g.dz
        return d if g.is_2d else d + op.right_diff(V, Y, g.dy)

    def slow_tendencies(self, s: State, pr, forcing: Optional[Tendencies]):
        g, b = self.g, self.base
        U, V, W, Wi = s.U, s.V, s.W, s.W[:, 1:-1]
        qt = pr["q"][:, :self.opt.n_water].sum(1) if self.opt.n_water else torch.zeros_like(pr["rho"])
        pp = pressure_perturbation(s.Th_p, b)
        cq = 1.0 / (1.0 + qt)
        cqx, cqz = op.left_mean(cq, X), op.z_face_mean(cq, g.w_up, g.w_dn)
        cqy = cqx if g.is_2d else op.left_mean(cq, Y)

        # momentum: advection + pressure gradient + buoyancy
        RU = self._advect(pr["u"], op.left_mean(U, X), op.left_mean(V, X), op.left_mean(Wi, X)) \
            - cqx * op.left_diff(pp, X, g.dx)
        if g.is_2d:
            RV = self._advect(pr["v"], U, V, Wi)
        else:
            RV = self._advect(pr["v"], op.left_mean(U, Y), op.left_mean(V, Y), op.left_mean(Wi, Y)) \
                - cqy * op.left_diff(pp, Y, g.dy)
        Uz = op.pad_lids(op.z_face_mean(U, g.w_up, g.w_dn))
        Vz = op.pad_lids(op.z_face_mean(V, g.w_up, g.w_dn))
        rhom_p = s.rho_p * (1 + qt) + b.rho_d * (qt - self.qv_base)
        RW = self._advect(pr["w"], Uz, Vz, 0.5 * (W[:, 1:] + W[:, :-1]), z_from_w=True) \
            - cqz * ((pp[:, 1:] - pp[:, :-1]) / g.dzf + G * op.z_face_mean(rhom_p, g.w_up, g.w_dn))
        f = self.opt.coriolis_f
        if f:
            dU = U - pr["rho"] * b.u if g.is_2d else U - op.left_mean(pr["rho"], X) * b.u
            dV = V - pr["rho"] * b.v if g.is_2d else V - op.left_mean(pr["rho"], Y) * b.v
            if g.is_2d:                                 # v lives at centres in x
                RU = RU + f * op.left_mean(dV, X)
                RV = RV - f * 0.5 * (dU + dU.roll(-1, X))
            else:
                RU = RU + f * op.left_mean(0.5 * (dV + dV.roll(-1, Y)), X)
                RV = RV - f * op.left_mean(0.5 * (dU + dU.roll(-1, X)), Y)
        Rrho = -self.mass_divergence(U, V, W)
        th = pr["thm_p"] + (b.theta_m - THETA_REF)
        RTh = THETA_REF * Rrho + self._advect(th, U, V, Wi)
        if forcing is not None:
            RU, RV, RW, RTh = RU + forcing.U, RV + forcing.V, RW + forcing.W, RTh + forcing.Th
        return RU, RV, RW, Rrho, RTh, (cqx, cqy, cqz)

    # ------------------------------------------------------------------ acoustic loop
    def _acoustic(self, s0: State, s: State, pr, tend, dts: float, n: int):
        """Advance s0 by n*dts using slow tendencies from s. Returns new state and mean mass fluxes."""
        g, b, o = self.g, self.base, self.opt
        RU, RV, RW, Rrho, RTh, (cqx, cqy, cqz) = tend
        up, dn = 0.5 * (1 + o.off_centring), 0.5 * (1 - o.off_centring)
        thm = b.theta_m + pr["thm_p"]
        c2 = GAMMA * (b.p + pressure_perturbation(s.Th_p, b)) / (b.Th + s.Th_p)   # dp/dTh
        thx, thz = op.left_mean(thm, X), op.z_face_mean(thm, g.w_up, g.w_dn)
        thy = thx if g.is_2d else op.left_mean(thm, Y)

        # vertically implicit operator for W'' on interior faces
        dzl, dzu = g.dz[:-1], g.dz[1:]
        k2 = (dts * up) ** 2
        cl, cu = c2[:, :-1], c2[:, 1:]
        thz_full = op.pad_lids(thz)
        A = -k2 * (cqz * cl * thz_full[:, :-2] / (dzl * g.dzf) - G * g.w_dn / dzl)
        C = -k2 * (cqz * cu * thz_full[:, 2:] / (dzu * g.dzf) + G * g.w_up / dzu)
        D = 1 - k2 * (-cqz * thz / g.dzf * (cu / dzu + cl / dzl) + G * (g.w_dn / dzl - g.w_up / dzu))
        solver = op.Tridiagonal(A, D, C)

        Up, Vp, Wp = s0.U - s.U, s0.V - s.V, (s0.W - s.W)[:, 1:-1]
        rp, tp = s0.rho_p - s.rho_p, s0.Th_p - s.Th_p
        Wstar = s.W[:, 1:-1]
        sumU, sumV, sumW = 0.0, 0.0, 0.0
        pp = c2 * tp
        pp_old = pp
        for _ in range(n):
            pd = pp + o.divergence_damping * (pp - pp_old)
            Up = Up + dts * (RU - cqx * op.left_diff(pd, X, g.dx))
            Vp = Vp + dts * (RV if g.is_2d else RV - cqy * op.left_diff(pd, Y, g.dy))
            Dh = op.right_diff(Up, X, g.dx)
            DhT = op.right_diff(Up * thx, X, g.dx)
            if not g.is_2d:
                Dh = Dh + op.right_diff(Vp, Y, g.dy)
                DhT = DhT + op.right_diff(Vp * thy, Y, g.dy)
            r_hat = rp + dts * (Rrho - Dh - dn * op.z_div(Wp, g.dz))
            t_hat = tp + dts * (RTh - DhT - dn * op.z_div(Wp * thz, g.dz))
            pm, rm = c2 * (up * t_hat + dn * tp), up * r_hat + dn * rp
            rhs = Wp + dts * (RW - cqz * (pm[:, 1:] - pm[:, :-1]) / g.dzf
                              - G * op.z_face_mean(rm, g.w_up, g.w_dn))
            Wn = solver.solve(rhs)
            if self.sponge is not None:                 # implicit Rayleigh damping of full w (Klemp et al. 2008)
                Wn = (Wn + Wstar) / (1 + dts * self.sponge) - Wstar
            rp = r_hat - dts * up * op.z_div(Wn, g.dz)
            tp = t_hat - dts * up * op.z_div(Wn * thz, g.dz)
            sumU, sumV, sumW = sumU + Up, sumV + Vp, sumW + up * Wn + dn * Wp
            Wp = Wn
            pp_old, pp = pp, c2 * tp
        new = replace(s, rho_p=s.rho_p + rp, U=s.U + Up, V=s.V + Vp,
                      W=op.pad_lids(Wstar + Wp), Th_p=s.Th_p + tp)
        return new, (s.U + sumU / n, s.V + sumV / n, Wstar + sumW / n)

    # ------------------------------------------------------------------ scalars
    def _scalars(self, Q0, q, flux, dt, sgs, limit, q0=None):
        """rho q at the new level from time-mean mass fluxes consistent with the new density."""
        g = self.g
        mx, my, mz = (m[:, None] for m in flux)
        fx = op.left_flux5(q, mx, X)
        fy = None if g.is_2d else op.left_flux5(q, my, Y)
        fz = op.z_flux3(q, mz, g.w_up, g.w_dn)
        if sgs is not None:
            fx, fz = fx + sgs[0], fz + sgs[2]
            fy = None if g.is_2d else fy + sgs[1]

        def div(a, b, c):
            d = op.right_diff(a, X, g.dx) + op.z_div(c, g.dz)
            return d if b is None else d + op.right_diff(b, Y, g.dy)

        if not limit:
            return Q0 - dt * div(fx, fy, fz)
        # Skamarock (2006) positive-definite renormalisation of everything beyond the upwind flux
        lx, lz = op.left_flux1(q0, mx, X), op.z_flux1(q0, mz)
        ly = None if g.is_2d else op.left_flux1(q0, my, Y)
        low = Q0 - dt * div(lx, ly, lz)
        ax, az = fx - lx, op.pad_lids(fz - lz)
        out = (ax.roll(-1, X).clamp(min=0) - ax.clamp(max=0)) / g.dx \
            + (az[..., 1:, :, :].clamp(min=0) - az[..., :-1, :, :].clamp(max=0)) / g.dz
        if fy is not None:
            ay = fy - ly
            out = out + (ay.roll(-1, Y).clamp(min=0) - ay.clamp(max=0)) / g.dy
        r = (low.clamp(min=0) / (dt * out + 1e-30)).clamp(max=1.0)
        ax = ax * torch.where(ax > 0, r.roll(1, X), r)
        azi = az[..., 1:-1, :, :]
        azi = azi * torch.where(azi > 0, r[..., :-1, :, :], r[..., 1:, :, :])
        ay = None if fy is None else ay * torch.where(ay > 0, r.roll(1, Y), r)
        return low - dt * div(ax, ay, azi)

    # ------------------------------------------------------------------ public step
    def step(self, s0: State, dt: float, forcing: Optional[Tendencies] = None) -> State:
        n = self.opt.acoustic_substeps
        stages = ((dt / 3, 1), (dt / 2, n // 2), (dt, n))
        s, nq = s0, s0.Q.shape[1]
        q0 = None
        for i, (h, m) in enumerate(stages):
            pr = self.primitives(s)
            if i == 0:
                q0 = pr["q"]
            tend = self.slow_tendencies(s, pr, forcing)
            new, flux = self._acoustic(s0, s, pr, tend, h / m, m)
            if nq:
                fq = None if forcing is None else forcing.Q
                Q = self._scalars(s0.Q, pr["q"], flux, h, fq,
                                  limit=self.opt.positive_definite and i == 2, q0=q0)
                new = replace(new, Q=Q)
            s = new
        return replace(s, time=s0.time + dt, step=s0.step + 1)
