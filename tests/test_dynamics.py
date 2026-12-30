import math

import numpy as np
import pytest
import torch
from conftest import core_for, grid2d, integrate

from neuralwrf import analytic, cases
from neuralwrf.diagnostics import budgets
from neuralwrf.dynamics import Dycore, DynamicsOptions
from neuralwrf.grid import Grid
from neuralwrf.state import exner, make_state


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_resting_stratified_atmosphere_stays_exactly_at_rest(dtype):
    g = Grid(16, 1, 20, 1000.0, 1000.0, np.linspace(0, 1, 21) ** 1.5 * 15e3, dtype=dtype)   # stretched levels
    base, s = cases.rest(g)
    s = integrate(core_for(g, base), s, 10.0, 50)
    assert max(float(t.abs().max()) for t in (s.U, s.V, s.W, s.rho_p, s.Th_p)) == 0.0


def test_mass_heat_and_tracer_are_conserved_to_roundoff():
    g = grid2d()
    base, s = cases.density_current(g, xr=2000., zr=1000., zc=2000.)
    q = torch.zeros(1, 1, g.nz, 1, g.nx, dtype=g.dtype)
    q[..., 5:10, :, 20:30] = 1.0
    s = make_state(g, base, theta_m_p=(s.Th_p / base.rho_d) * 0 + cases_theta(g), q=q)
    core = core_for(g, base)
    b0 = budgets(core, s)
    s = integrate(core, s, 1.0, 300)
    b = budgets(core, s)
    for k in ("dry_mass", "heat", "tracer"):
        assert abs(b[k] / b0[k] - 1) < 1e-13, k
    assert b["kinetic_energy"] > 1e6 * max(b0["kinetic_energy"], 1e-30) or b["kinetic_energy"] > 1e8
    assert float(s.Q.min()) >= -1e-18                         # positive-definite limiter


def cases_theta(g):
    z, x = torch.as_tensor(g.zc).reshape(-1, 1, 1), torch.as_tensor(g.x)
    r = torch.sqrt(((x - x.mean()) / 2000) ** 2 + ((z - 2000) / 1000) ** 2).clamp(max=1)
    return -8 * 0.5 * (torch.cos(math.pi * r) + 1)


def test_uniform_tracer_and_theta_stay_uniform_in_a_violent_flow():
    """Scalar transport must use the same mass fluxes as continuity."""
    g = grid2d()
    base, _ = cases.density_current(g)
    s = make_state(g, base, theta_m_p=cases_theta(g), q=torch.full((1, 1, g.nz, 1, g.nx), 0.37, dtype=g.dtype))
    core = core_for(g, base)
    s = integrate(core, s, 1.0, 200)
    assert float((core.primitives(s)["q"] - 0.37).abs().max()) < 1e-13
    assert float(s.W.abs().max()) > 1.0


def test_translation_of_a_smooth_tracer_converges_at_high_order():
    err = []
    for n in (16, 32, 64):
        g = Grid.uniform(n, 1, 4, 16e3, 1e3, 4e3, dtype=torch.float64)
        base, _ = cases.uniform_wind(g)
        x = torch.as_tensor(g.x)
        h = g.dx
        k = 2 * math.pi / 16e3
        prof = lambda x: 2 + (torch.cos(k * (x - h / 2)) - torch.cos(k * (x + h / 2))) / (k * h)
        s = make_state(g, base, u=20.0, q=prof(x).expand(1, 1, 4, 1, n))
        dt = 200.0 * 16 / n / 8
        s = integrate(core_for(g, base, acoustic_substeps=2 * max(1, math.ceil(350 * dt / h))), s, dt, round(800 / dt))
        err.append(float((core_for(g, base).primitives(s)["q"][0, 0, 0, 0] - prof(x)).abs().max()))
    assert math.log2(err[1] / err[2]) > 2.8        # third order in time caps the asymptotic rate
    assert err[-1] < 1e-3


def test_inertial_oscillation_matches_the_analytic_rotation():
    g = grid2d(nx=8, nz=5, lx=8e3, lz=5e3)
    f, dt, n = 1e-4, 20.0, 1000
    base, s = cases.rest(g, brunt_vaisala=0.0)
    s = make_state(g, base, u=10.0)
    core = core_for(g, base, coriolis_f=f)
    pr = core.primitives(integrate(core, s, dt, n))
    assert float((pr["u"] - 10 * math.cos(f * dt * n)).abs().max()) < 1e-6
    assert float((pr["v"] + 10 * math.sin(f * dt * n)).abs().max()) < 1e-6


def _wave_error(dx, dt, T=900.0):
    g = Grid.uniform(round(300e3 / dx), 1, round(20e3 / dx), 300e3, 1e3, 10e3, dtype=torch.float64)
    base, s = cases.gravity_wave(g)
    core = core_for(g, base)
    s = integrate(core, s, dt, round(T / dt))
    p = core.pressure(s)
    T_ = ((core.primitives(s)["thm_p"] + base.theta_m) * exner(p) - base.theta_m * exner(base.p))[0, :, 0].numpy()
    ex = analytic.isothermal_gravity_wave(g.x, g.zc, T, n_modes=150)["T"]
    return math.sqrt(((T_ - ex) ** 2).mean() / (ex ** 2).mean())


def test_analytic_wave_reproduces_its_initial_condition():
    g = Grid.uniform(300, 1, 20, 300e3, 1e3, 10e3, dtype=torch.float64)
    ex = analytic.isothermal_gravity_wave(g.x, g.zc, 0.0)
    delta = 9.81 / (287 * 250)
    T = 0.01 * np.exp(delta * g.zc[:, None] / 2 - ((g.x - 100e3) / 5e3) ** 2) * np.sin(np.pi * g.zc[:, None] / 10e3)
    assert np.abs(ex["T"] - T).max() < 1e-12
    assert np.abs(ex["p"]).max() < 1e-9 and np.abs(ex["w"]).max() < 1e-12


@pytest.mark.slow
def test_gravity_wave_converges_to_the_exact_compressible_solution():
    e = [_wave_error(2000.0, 8.0), _wave_error(1000.0, 4.0)]
    assert math.log2(e[0] / e[1]) > 1.6
    assert e[1] < 0.12


def test_time_integration_is_second_order_when_the_damping_is_off():
    """Any inconsistency between the slow and the acoustic form of a term drops this to first order.

    No mean wind: with one, forward-backward acoustic splitting itself leaves a small error that is
    first order in the sub-step length (docs/VERIFICATION.md), which would mask the check.
    """
    g = grid2d(nx=32, nz=10, lx=32e3, lz=10e3)
    base, s0 = cases.gravity_wave(g, xc=16e3, d=5e3, u0=0.0, dT=0.1)

    def end(dt):
        core = core_for(g, base, off_centring=0.0, divergence_damping=0.0, acoustic_substeps=6)
        return integrate(core, s0, dt, round(240 / dt)).W

    ref = end(0.5)
    e = [float((end(dt) - ref).abs().max()) for dt in (8.0, 4.0)]
    assert math.log2(e[0] / e[1]) > 1.8


def test_three_dimensional_core_reduces_to_the_slice_and_respects_rotation():
    kw = dict(lz=4000.0, dtype=torch.float64)
    g2 = Grid.uniform(24, 1, 10, 9600., 400., **kw)
    b2, s2 = cases.density_current(g2, xr=2000., zr=1000., zc=2000.)
    a = integrate(core_for(g2, b2), s2, 2.0, 60)
    gx, gy = Grid.uniform(24, 6, 10, 9600., 2400., **kw), Grid.uniform(6, 24, 10, 2400., 9600., **kw)
    bx, sx = cases.density_current(gx, xr=2000., zr=1000., zc=2000.)
    c = integrate(core_for(gx, bx), sx, 2.0, 60)
    assert torch.allclose(c.W[:, :, :1], a.W, atol=1e-12) and torch.allclose(c.U[:, :, 3:4], a.U, atol=1e-12)
    # the same flow laid along y must be the transpose
    sy = sx.map(lambda t: t.transpose(-1, -2))
    sy.U, sy.V = sy.V, sy.U
    d = integrate(core_for(gy, bx), sy, 2.0, 60)
    assert torch.allclose(d.W.transpose(-1, -2), c.W, atol=1e-12)
    assert torch.allclose(d.V.transpose(-1, -2), c.U, atol=1e-12)


def test_mirror_symmetry_is_preserved():
    g = grid2d()
    base, _ = cases.density_current(g)
    s = integrate(core_for(g, base), make_state(g, base, theta_m_p=cases_theta(g)), 1.0, 200)
    assert float((s.Th_p - s.Th_p.flip(-1)).abs().max()) < 1e-9
    assert float((s.U + s.U.flip(-1).roll(1, -1)).abs().max()) < 1e-9


def test_gradient_through_the_solver_matches_finite_differences():
    g = grid2d(nx=16, nz=8, lx=6400., lz=3200.)
    base, _ = cases.density_current(g)
    core = core_for(g, base, acoustic_substeps=4)

    def loss(a):
        s = make_state(g, base)
        th = a * cases_theta(g)
        s.rho_p = -base.rho_d * th / (base.theta_m + th)
        s.rho_p = s.rho_p.expand(1, g.nz, 1, g.nx)
        for _ in range(20):
            s = core.step(s, 2.0)
        return (core.primitives(s)["w"] ** 2).mean()

    a = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    grad = torch.autograd.grad(loss(a), a)[0]
    h = 1e-5
    fd = (loss(torch.tensor(1 + h, dtype=torch.float64)) - loss(torch.tensor(1 - h, dtype=torch.float64))) / (2 * h)
    assert abs(float(grad / fd) - 1) < 1e-6


def test_options_reject_odd_substeps():
    with pytest.raises(ValueError):
        DynamicsOptions(acoustic_substeps=5)
