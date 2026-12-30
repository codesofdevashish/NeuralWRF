"""Idealised initial states. Each returns (BaseState, State)."""
from __future__ import annotations

import numpy as np
import torch

from .analytic import isothermal_theta
from .constants import CP, G, KAPPA, P0, RD, RV_RD
from .grid import Grid
from .state import BaseState, exner, make_state, saturation_mixing_ratio


def _mesh(g: Grid):
    return np.meshgrid(g.zc, g.y, g.x, indexing="ij")


def _periodic(x, x0, L):
    return (x - x0 + 0.5 * L) % L - 0.5 * L


def rest(g: Grid, theta0=300.0, brunt_vaisala=0.01):
    base = BaseState.build(g, lambda z: theta0 * np.exp(brunt_vaisala ** 2 * z / G))
    return base, make_state(g, base)


def uniform_wind(g: Grid, u0=10.0, v0=0.0, theta0=300.0):
    base = BaseState.build(g, lambda z: theta0 + 0 * z)
    return base, make_state(g, base, u=u0, v=v0)


def density_current(g: Grid, amplitude=-15.0, xr=4000.0, zr=2000.0, zc=3000.0, x_centre=None,
                    theta0=300.0, brunt_vaisala=0.0, shear=0.0):
    """Straka et al. (1993): elliptical cold bubble, prescribed as a *temperature* perturbation.

    The periodic domain contains both outflow fronts, which by symmetry equals the
    published half-domain with a wall at the bubble centre.
    """
    base = BaseState.build(g, lambda z: theta0 * np.exp(brunt_vaisala ** 2 * z / G))
    Z, _, XX = _mesh(g)
    L = g.nx * g.dx
    x0 = 0.5 * L if x_centre is None else x_centre
    r = np.sqrt((_periodic(XX, x0, L) / xr) ** 2 + ((Z - zc) / zr) ** 2)
    dT = np.where(r <= 1, amplitude * 0.5 * (np.cos(np.pi * r) + 1), 0.0)
    pi = exner(base.p).cpu().numpy().astype(float)
    return base, make_state(g, base, theta_m_p=dT / pi, u=shear * (Z - 0.5 * g.zf[-1]))


def gravity_wave(g: Grid, dT=0.01, T0=250.0, xc=100e3, d=5e3, u0=20.0):
    """Baldauf & Brdar (2013) small-scale channel test; exact solution in ``analytic.py``."""
    base = BaseState.build(g, lambda z: isothermal_theta(z, T0))
    Z, _, XX = _mesh(g)
    H = g.zf[-1]
    T = dT * np.exp(G * Z / (2 * RD * T0)) * np.exp(-(_periodic(XX, xc, g.nx * g.dx) / d) ** 2) * np.sin(np.pi * Z / H)
    pi = exner(base.p).cpu().numpy().astype(float)
    return base, make_state(g, base, theta_m_p=T / pi, u=u0)


def warm_bubble(g: Grid, amplitude=2.0, radius=2000.0, zc=2000.0, theta0=300.0):
    base = BaseState.build(g, lambda z: theta0 + 0 * z)
    Z, YY, XX = _mesh(g)
    dx = _periodic(XX, 0.5 * g.nx * g.dx, g.nx * g.dx)
    dy = 0 if g.is_2d else _periodic(YY, 0.5 * g.ny * g.dy, g.ny * g.dy)
    r = np.minimum(np.sqrt(dx ** 2 + dy ** 2 + (Z - zc) ** 2) / radius, 1)
    return base, make_state(g, base, theta_m_p=amplitude * np.cos(0.5 * np.pi * r) ** 2)


def weisman_klemp_theta(z, theta0=300.0, theta_tr=343.0, z_tr=12e3, T_tr=213.0):
    z = np.asarray(z, float)
    return np.where(z <= z_tr, theta0 + (theta_tr - theta0) * (z / z_tr) ** 1.25,
                    theta_tr * np.exp(G * (z - z_tr) / (CP * T_tr)))


def weisman_klemp_rh(z, z_tr=12e3):
    z = np.asarray(z, float)
    return np.where(z <= z_tr, 1 - 0.75 * (z / z_tr) ** 1.25, 0.25)


def dcmip_wind(z, us=30.0, uc=15.0, zs=5000.0, dzu=1000.0):
    """Zonal wind of the DCMIP2016 supercell test at the equator (Zarzycki et al. 2019, Eq. 3)."""
    z = np.asarray(z, float)
    mid = (-0.8 + 3 * z / zs - 1.25 * (z / zs) ** 2) * us - uc
    return np.where(z < zs - dzu, us * z / zs - uc, np.where(z > zs + dzu, us - uc, mid))


def supercell(g: Grid, wind="dcmip", shear=30.0, qv_max=0.014, amplitude=3.0,
              bubble_xr=10e3, bubble_zr=1500.0, bubble_zc=1500.0):
    """Splitting supercell: Weisman & Klemp (1982) sounding with the DCMIP2016 bubble and wind.

    ``wind``: "dcmip" (linear shear to 5 km, frame speed 15 m/s) or "tanh" (30 tanh(z/3 km), same frame).
    Planar and non-rotating, so it corresponds to the equator of the DCMIP2016 reduced-radius sphere.
    """
    if wind not in ("dcmip", "tanh"):
        raise ValueError("wind must be 'dcmip' or 'tanh'")
    profile = (lambda z: dcmip_wind(z, us=shear)) if wind == "dcmip" else \
              (lambda z: shear * np.tanh(np.asarray(z) / 3000.0) - 15.0)
    base = BaseState.build(g, weisman_klemp_theta, rel_hum=weisman_klemp_rh, qv_max=qv_max, u=profile)
    Z, YY, XX = _mesh(g)
    dx = _periodic(XX, 0.5 * g.nx * g.dx, g.nx * g.dx) / bubble_xr
    dy = 0 if g.is_2d else _periodic(YY, 0.5 * g.ny * g.dy, g.ny * g.dy) / bubble_xr
    r = np.minimum(np.sqrt(dx ** 2 + dy ** 2 + ((Z - bubble_zc) / bubble_zr) ** 2), 1)
    dth = amplitude * np.cos(0.5 * np.pi * r) ** 2
    qv = base.qv.cpu().numpy().astype(float)
    q = np.zeros((3, *Z.shape))
    q[0] = qv
    return base, make_state(g, base, theta_m_p=dth * (1 + RV_RD * qv), u=base.u.cpu().numpy(), q=q)


CASES = {f.__name__: f for f in (rest, uniform_wind, density_current, gravity_wave, warm_bubble, supercell)}
