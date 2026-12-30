import numpy as np
import pytest
import torch
from conftest import core_for, grid2d, integrate
from test_dynamics import cases_theta

from neuralwrf import cases
from neuralwrf.closures import ConstantK, NeuralMixedClosure, Smagorinsky, TunedMixedClosure
from neuralwrf.constants import CP, LV, RV_RD
from neuralwrf.diagnostics import budgets
from neuralwrf.dynamics import Dycore, DynamicsOptions
from neuralwrf.grid import Grid
from neuralwrf.physics import Kessler
from neuralwrf.state import exner, make_state


def random_net():
    m = NeuralMixedClosure().double()
    for p in m.net.parameters():
        torch.nn.init.normal_(p, std=0.5)
    return m.requires_grad_(False)


CLOSURES = [ConstantK(75.0), ConstantK(75.0, True), Smagorinsky(0.2), random_net, lambda: TunedMixedClosure().double()]


def _flow(three_d=False):
    g = Grid.uniform(20, 12, 10, 8000., 4800., 4000., dtype=torch.float64) if three_d else grid2d(32, 10)
    base, _ = cases.rest(g)
    sh = (1, g.nz, g.ny, g.nx)
    s = make_state(g, base, u=torch.randn(sh) * 5, v=torch.randn(sh) * 5, theta_m_p=torch.randn(sh),
                   w=torch.randn(1, g.nz + 1, g.ny, g.nx), q=torch.rand(1, 1, *sh[1:]))
    return g, base, s


@pytest.mark.parametrize("three_d", [False, True])
@pytest.mark.parametrize("make", CLOSURES)
def test_every_closure_conserves_by_construction(make, three_d):
    """Holds for an untrained, random network too: conservation is structural."""
    c = make() if not hasattr(make, "coefficients") else make
    g, base, s = _flow(three_d)
    t = c(core_for(g, base).primitives(s), g, base)
    for n in ("U", "V", "Th"):
        f = getattr(t, n)
        total = float(((f * g.dz).sum().abs() / (f * g.dz).abs().sum()).detach())
        assert total < 1e-12, n


@pytest.mark.parametrize("three_d", [False, True])
def test_mixing_cannot_make_water_negative_or_create_it(three_d):
    """Regression: vapour diffused against a base profile went negative near 11 km in the supercell run."""
    g, base, s = _flow(three_d)
    base.qv = torch.linspace(1.0, 0.01, g.nz, dtype=g.dtype).reshape(-1, 1, 1)
    q = torch.zeros(1, 1, g.nz, g.ny, g.nx, dtype=g.dtype)
    q[..., 4:9] = 1.0
    s.Q = q * (base.rho_d + s.rho_p)[:, None]
    core = core_for(g, base)
    before = float((s.Q * g.dz).sum())
    n = integrate(core, s, 2.0, 40, ConstantK(1500.0))
    assert float(n.Q.min()) > -1e-16
    assert abs(float((n.Q * g.dz).sum()) / before - 1) < 1e-13


def test_neural_coefficients_respect_their_bounds():
    g, base, s = _flow()
    c = random_net().coefficients(core_for(g, base).primitives(s), g, base)
    assert float(c.Km.min()) >= 0 and float(c.Kh.min()) >= 0
    assert -0.25 <= float(c.Cm.min()) and float(c.Cm.max()) <= 0.5
    fresh = NeuralMixedClosure().double().coefficients(core_for(g, base).primitives(s), g, base)
    assert float(fresh.Cm.abs().max()) < 1e-6


@pytest.mark.parametrize("make", CLOSURES)
def test_closures_commute_with_reflection(make):
    g, base, s = _flow()
    m, core = make() if not hasattr(make, "coefficients") else make, core_for(g, base)
    s.V = s.V * 0
    r = s.map(lambda t: t.flip(-1))
    r.U = -r.U.roll(1, -1)                                   # x faces shift by one under reflection
    a, b = m(core.primitives(s), g, base), m(core.primitives(r), g, base)
    assert torch.allclose(a.Th.flip(-1), b.Th, atol=1e-12)
    assert torch.allclose(a.W.flip(-1), b.W, atol=1e-12)
    assert torch.allclose(a.U.flip(-1).roll(1, -1), -b.U, atol=1e-12)


def test_down_gradient_closures_dissipate_kinetic_energy():
    g, base, s = _flow()
    core = core_for(g, base)
    pr = core.primitives(s)
    for c in (ConstantK(50.0, True), Smagorinsky(0.2)):
        t = c(pr, g, base)
        work = (pr["u"] * t.U * g.dz).sum() + (pr["v"] * t.V * g.dz).sum() + (pr["w"][:, 1:-1] * t.W * g.dzf).sum()
        assert float(work) < 0


def test_constant_k_diffuses_a_sine_at_the_analytic_rate():
    g = grid2d(nx=64, nz=5, lx=6400., lz=5000.)
    base, _ = cases.rest(g, brunt_vaisala=0.0)
    k = 2 * np.pi / 6400.
    s = make_state(g, base, v=torch.sin(k * torch.as_tensor(g.x)))
    core = core_for(g, base, acoustic_substeps=10)
    s = integrate(core, s, 1.0, 600, ConstantK(75.0))
    keff = 2 / g.dx * np.sin(k * g.dx / 2)                     # second-order operator's own wavenumber
    assert float(core.primitives(s)["v"].max()) == pytest.approx(np.exp(-75 * keff ** 2 * 600) * np.cos(k * 50), rel=2e-3)


def _moist(nx=24, ny=1, nz=20):
    g = Grid.uniform(nx, ny, nz, nx * 1000., ny * 1000., 20e3, dtype=torch.float64)
    base, s = cases.supercell(g, bubble_xr=4000.)
    return g, base, s, Dycore(g, base, DynamicsOptions(n_water=3, acoustic_substeps=6))


def test_moist_base_state_is_balanced():
    g, base, _, core = _moist()
    s = make_state(g, base, q=torch.stack([base.qv.expand(g.nz, 1, g.nx), *[torch.zeros(g.nz, 1, g.nx, dtype=g.dtype)] * 2]))
    s = integrate(core, s, 5.0, 20)
    assert float(s.W.abs().max()) < 1e-11


def test_kessler_conserves_water_and_moist_enthalpy_and_stays_positive():
    g, base, s, core = _moist()
    s.Q = s.Q.clone()
    s.Q[:, 0] *= 1 + 0.5 * torch.rand_like(s.Q[:, 0])
    s.Q[:, 1] = 3e-3 * torch.rand_like(s.Q[:, 1])
    s.Q[:, 2] = 5e-3 * torch.rand_like(s.Q[:, 2])
    s.Th_p = s.Th_p + 0
    b0 = budgets(core, s)
    k = Kessler()
    rho = base.rho_d + s.rho_p
    h = lambda s: (base.Th + s.Th_p) / rho / (1 + RV_RD * s.Q[:, 0] / rho)
    pi, th0, qv0 = exner(core.pressure(s)), h(s), s.Q[:, 0] / rho
    n = k(s, g, base, 10.0)
    assert float(n.Q.min()) >= 0
    b = budgets(core, n)
    assert abs(b["water_plus_rain"] / b0["water_plus_rain"] - 1) < 1e-13
    assert b["surface_rain"] > 0
    # cp pi dtheta = -Lv dqv for every cell
    assert torch.allclose(CP * pi * (h(n) - th0), -LV * (n.Q[:, 0] / rho - qv0), atol=1e-7)


def test_rain_is_accumulated_once_when_sedimentation_is_substepped():
    g, base, s, core = _moist(nz=40)
    s.Q = s.Q.clone()
    s.Q[:, 2, :8] = 8e-3
    before = float((s.Q.sum(1) * g.dz).sum() * g.dx * g.dy)
    n = Kessler()(s, g, base, 200.0)                              # rain falls several layers in one call
    after = budgets(core, n)
    assert after["surface_rain"] > 0.2 * float((s.Q[:, 2] * g.dz).sum() * g.dx * g.dy)
    assert abs(after["water_plus_rain"] / before - 1) < 1e-13


def test_buoyancy_includes_vapour_and_condensate_loading():
    """Initial vertical acceleration against -g (rho_m - rho_m_base) / rho_m worked out by hand."""
    g, base, s, core = _moist()
    k, i = 6, 12
    q = torch.zeros(3, g.nz, 1, g.nx, dtype=g.dtype)
    q[0] = base.qv
    q[0, k, 0, i] += 2e-3
    q[1, k, 0, i] = 5e-3
    s = make_state(g, base, q=q)                                  # pressure and theta_m at base values
    RW = core.slow_tendencies(s, core.primitives(s), None)[2]
    rho, qv = base.rho_d.ravel(), base.qv.ravel()
    excess = rho[k] * 7e-3 / 2                                    # mean over the two cells sharing the face
    qt = 0.5 * (qv[k] + 7e-3 + qv[k - 1])
    damp = 0.5 * (1 / (1 + qv[k] + 7e-3) + 1 / (1 + qv[k - 1]))
    assert float(RW[0, k - 1, 0, i]) == pytest.approx(float(-9.81 * excess * damp), rel=1e-9)
    assert float(damp) == pytest.approx(float(1 / (1 + qt)), rel=1e-4)


def test_kessler_leaves_dry_subsaturated_air_alone():
    g, base, s, core = _moist()
    s.Q = s.Q * 0.3
    n = Kessler()(s, g, base, 10.0)
    assert torch.allclose(n.Q, s.Q, atol=1e-18) and torch.allclose(n.Th_p, s.Th_p, atol=1e-10)


def test_coupled_moist_step_closes_the_water_budget():
    g, base, s, core = _moist()
    b0 = budgets(core, s)
    s = integrate(core, s, 6.0, 200, Smagorinsky(0.25), Kessler())
    b = budgets(core, s)
    assert b["surface_rain"] > 0 and float(core.primitives(s)["w"].max()) > 3
    assert abs(b["water_plus_rain"] / b0["water_plus_rain"] - 1) < 1e-12
    assert abs(b["dry_mass"] / b0["dry_mass"] - 1) < 1e-13
