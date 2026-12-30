"""Kessler warm-rain microphysics (Kessler 1969; Klemp & Wilhelmson 1978).

Species transfers are pairwise, so water is conserved to round-off: whatever
leaves one category enters another or crosses the surface as rain. Q order is
(qv, qc, qr) as rho_d*q.
"""
from __future__ import annotations

from dataclasses import replace

import torch

from ..constants import CP, G, LV, RV_RD
from ..state import BaseState, State, exner, pressure_perturbation, saturation_mixing_ratio


class Kessler:
    module_id = "microphysics.kessler"
    species = ("qv", "qc", "qr")

    def __init__(self, autoconversion_rate: float = 1e-3, autoconversion_threshold: float = 1e-3,
                 accretion_rate: float = 2.2):
        self.k1, self.a, self.k2 = autoconversion_rate, autoconversion_threshold, accretion_rate

    def fall_speed(self, qr, rho, rho_sfc):
        return 36.34 * (1e-3 * rho * qr.clamp(min=0) + 1e-20) ** 0.1346 * torch.sqrt(rho_sfc / rho)

    def __call__(self, s: State, g, base: BaseState, dt: float) -> State:
        rho = base.rho_d + s.rho_p
        qv, qc, qr = (s.Q[:, i] / rho for i in range(3))
        p = base.p + pressure_perturbation(s.Th_p, base)
        pi = exner(p)
        theta = (base.Th + s.Th_p) / rho / (1 + RV_RD * qv)

        # sedimentation: upwind, sub-stepped so that the fall Courant number stays below 0.8
        rq = s.Q[:, 2].clamp(min=0)
        with torch.no_grad():
            cmax = float((self.fall_speed(qr, rho, rho[:, :1]) * dt / g.dz).max())
        n = max(1, int(cmax / 0.8) + 1)
        h, rain = dt / n, s.rain
        for _ in range(n):
            flux = rq * self.fall_speed(rq / rho, rho, rho[:, :1])      # downward through each cell's floor
            above = torch.cat([flux[:, 1:], torch.zeros_like(flux[:, :1])], 1)
            rq = rq + h * (above - flux) / g.dz
            rain = rain + h * flux[:, 0]
        qr = rq / rho

        # autoconversion and accretion: cloud -> rain, implicit in qc
        c0 = qc.clamp(min=0)
        moved = c0 - (c0 - dt * (self.k1 * (c0 - self.a)).clamp(min=0)) / (1 + dt * self.k2 * (qr.clamp(min=0) + 1e-20) ** 0.875)
        moved = torch.minimum(moved.clamp(min=0), c0)
        qc, qr = qc - moved, qr + moved

        # saturation adjustment and rain evaporation
        T = theta * pi
        qvs = saturation_mixing_ratio(p, T)
        cond = (qv - qvs) / (1 + qvs * 4093.0 * LV / CP / (T - 36.0) ** 2)
        cond = torch.maximum(cond, -qc.clamp(min=0))                    # cannot evaporate more cloud than exists
        r = 1e-3 * rho
        rqr = (r * qr.clamp(min=0) + 1e-20)
        rate = (1.6 + 124.9 * rqr ** 0.2046) * rqr ** 0.525 / (2.55e6 / (1e-2 * p * qvs) + 5.4e5) \
            * (qvs - qv).clamp(min=0) / (r * qvs)
        deficit = (-(qv - qvs) / (1 + qvs * 4093.0 * LV / CP / (T - 36.0) ** 2) - qc.clamp(min=0)).clamp(min=0)
        evap = torch.minimum(torch.minimum(dt * rate, deficit), qr.clamp(min=0))
        theta = theta + LV / (CP * pi) * (cond - evap)
        qv, qc, qr = qv - cond + evap, qc + cond, qr - evap

        Th_p = rho * theta * (1 + RV_RD * qv) - base.Th
        Q = torch.cat([torch.stack([qv, qc, qr], 1) * rho[:, None], s.Q[:, 3:]], 1)
        return replace(s, Th_p=Th_p, Q=Q, rain=rain)
