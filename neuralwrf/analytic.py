"""Exact solution of the linearised compressible equations for an isothermal channel.

Set-up of Baldauf & Brdar (2013, QJRMS 139, 1977-1989). Instead of their
closed-form Bessel expressions, each Fourier mode of the Bretherton-transformed
system is propagated with a 4x4 matrix exponential, which is exact up to
truncation in kx and serves as an independent derivation.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from .constants import G, GAMMA, KAPPA, P0, RD


def isothermal_gravity_wave(x, z, t, *, T0=250.0, H=10e3, L=300e3, xc=100e3, d=5e3, dT=0.01,
                            u0=20.0, ps=P0, n_modes=400):
    """Perturbations (u, w, T, p) at points x (1-D) and z (1-D) after time t; arrays (len(z), len(x))."""
    delta = G / (RD * T0)
    c2 = GAMMA * RD * T0
    rs = ps / (RD * T0)
    m = np.pi / H
    k = 2 * np.pi * np.arange(-n_modes, n_modes + 1) / L
    # Fourier coefficients of the periodic Gaussian exp(-(x-xc)^2/d^2)
    a = np.sqrt(np.pi) * d / L * np.exp(-(k * d) ** 2 / 4) * np.exp(-1j * k * xc)
    out = {n: np.zeros((len(z), len(x)), complex) for n in ("u", "w", "r", "p")}
    ex = np.exp(1j * np.outer(k, np.asarray(x) - u0 * t))
    for sgn in (1, -1):
        mm = sgn * m
        ez = np.exp(1j * mm * np.asarray(z)) * sgn / 2j              # sin(mz) = sum sgn e^{i sgn m z}/2i
        dm, dp = 1j * mm - delta / 2, 1j * mm + delta / 2
        amp = np.zeros((4, len(k)), complex)
        for n, kn in enumerate(k):
            A = np.array([[0, 0, 0, -1j * kn],
                          [0, 0, -G, -dm],
                          [-1j * kn, -dm, 0, 0],
                          [-c2 * 1j * kn, G - c2 * dp, 0, 0]], complex)
            amp[:, n] = expm(A * t)[:, 2] * (-dT / T0) * a[n]
        for i, name in enumerate(out):
            out[name] += np.outer(ez, np.ones(len(x))) * (amp[i] @ ex)
    z = np.asarray(z)[:, None]
    up, dn = np.exp(delta * z / 2), rs * np.exp(-delta * z / 2)
    u, w, r, p = up * out["u"].real, up * out["w"].real, dn * out["r"].real, dn * out["p"].real
    rho0 = rs * np.exp(-delta * z)
    p0 = rho0 * RD * T0
    T = T0 * (p / p0 - r / rho0)
    return dict(u=u, w=w, T=T, p=p, rho=r)


def isothermal_theta(z, T0=250.0, ps=P0):
    return T0 * (P0 / (ps * np.exp(-G * np.asarray(z) / (RD * T0)))) ** KAPPA
