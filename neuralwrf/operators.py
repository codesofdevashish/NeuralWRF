"""Pure numerical operators. No I/O, no physics, no state objects.

Horizontal reconstruction is 5th-order upwind-biased and vertical is 3rd-order
upwind-biased, dropping to 2nd order next to the lids (the WRF-ARW defaults).
``left`` means "between element n-1 and element n along the axis", so the same
routine serves mass points and staggered points.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

X, Y = -1, -2


def left_mean(f, ax):
    return 0.5 * (f + f.roll(1, ax))


def right_diff(flux, ax, d):
    """(flux[n+1] - flux[n]) / d"""
    return (flux.roll(-1, ax) - flux) / d


def left_diff(f, ax, d):
    """(f[n] - f[n-1]) / d"""
    return (f - f.roll(1, ax)) / d


def left_flux5(q, m, ax):
    """m * q reconstructed at n-1/2, upwinded by the sign of the mass flux m."""
    qm1, qm2, qm3 = q.roll(1, ax), q.roll(2, ax), q.roll(3, ax)
    qp1, qp2 = q.roll(-1, ax), q.roll(-2, ax)
    sym = 37.0 * (q + qm1) - 8.0 * (qp1 + qm2) + (qp2 + qm3)
    dis = 10.0 * (q - qm1) - 5.0 * (qp1 - qm2) + (qp2 - qm3)
    return (m * sym - m.abs() * dis) / 60.0


def left_flux1(q, m, ax):
    return m.clamp(min=0) * q.roll(1, ax) + m.clamp(max=0) * q


def z_flux3(q, m, w_up, w_dn):
    """Flux through interior interfaces. q: (..,n,y,x), m: (..,n-1,y,x)."""
    lo, hi = q[..., :-1, :, :], q[..., 1:, :, :]
    flux = m * (w_up * hi + w_dn * lo)
    if q.shape[-3] < 4:
        return flux
    a, b = q[..., :-3, :, :], q[..., 3:, :, :]
    c, d = q[..., 1:-2, :, :], q[..., 2:-1, :, :]
    mi = m[..., 1:-1, :, :]
    inner = (mi * (7.0 * (c + d) - (a + b)) + mi.abs() * ((b - a) - 3.0 * (d - c))) / 12.0
    return torch.cat([flux[..., :1, :, :], inner, flux[..., -1:, :, :]], dim=-3)


def z_flux1(q, m):
    return m.clamp(min=0) * q[..., :-1, :, :] + m.clamp(max=0) * q[..., 1:, :, :]


def pad_lids(f):
    """Add zero flux at the lower and upper lid."""
    return F.pad(f, (0, 0, 0, 0, 1, 1))


def z_div(flux_interior, dz):
    """Divergence of an interior-interface flux with closed lids."""
    f = pad_lids(flux_interior)
    return (f[..., 1:, :, :] - f[..., :-1, :, :]) / dz


def z_face_mean(f, w_up, w_dn):
    return w_up * f[..., 1:, :, :] + w_dn * f[..., :-1, :, :]


class Tridiagonal:
    """Thomas factorisation along dim -3, reusable for many right-hand sides."""

    def __init__(self, lower, diag, upper):
        a, b, c = lower.unbind(-3), diag.unbind(-3), upper.unbind(-3)
        inv, cp = [1.0 / b[0]], []
        cp.append(c[0] * inv[0])
        for k in range(1, len(b)):
            inv.append(1.0 / (b[k] - a[k] * cp[k - 1]))
            cp.append(c[k] * inv[k])
        self.a, self.inv, self.cp = a, inv, cp

    def solve(self, rhs):
        r = rhs.unbind(-3)
        y = [r[0] * self.inv[0]]
        for k in range(1, len(r)):
            y.append((r[k] - self.a[k] * y[k - 1]) * self.inv[k])
        for k in range(len(r) - 2, -1, -1):
            y[k] = y[k] - self.cp[k] * y[k + 1]
        return torch.stack(y, dim=-3)
