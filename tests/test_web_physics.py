"""The website's full physics has no PyTorch twin, so it is held against conservation laws and known solutions."""
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
pytestmark = pytest.mark.skipif(not (shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")), reason="no C compiler")


@pytest.fixture(scope="module")
def lib():
    from make_web_assets import native
    lb = native("double")
    lb.nw_emax.restype = __import__("ctypes").c_double
    return lb


class Run:
    def __init__(self, lib, shape, size, dt, prof, **par):
        from make_web_assets import PAR
        self.L, (self.nx, self.ny, self.nz), self.size = lib, shape, size
        p = dict(PS=1e5, ZRAT=1, OML=50, OLAPSE=0.14, Z0=0.1, WET=0.3, ALB=0.2, BUBR=1e4) | par
        for i in range(48):
            lib.nw_param(i, float(p.get(PAR[i], 0)) if i < len(PAR) else 0.0)
        z = (np.arange(self.nz) + 0.5) * size[2] / self.nz
        for w, a in enumerate(prof(z)):
            for k in range(self.nz):
                lib.nw_input(w, k, float(a[k]))
        assert lib.nw_init(2, *shape, *size, dt, 0, 0, 0, 500, 1500, 0, 1) == 0
        self.area = size[0] / self.nx * size[1] / self.ny
        self.vol = self.area * size[2] / self.nz
        self.p, self.r, self.t = (np.array([lib.nw_base(w, k) for k in range(self.nz)]) for w in range(3))

    def field(self, f):
        sy, sz, h = (self.L.nw_layout(i) for i in range(3))
        return np.ctypeslib.as_array(self.L.nw_field(f), (sz * self.nz,)).reshape(self.nz, -1, sy)[:, h:h + self.ny, 3:3 + self.nx]

    def q(self, n):
        return self.field(5 + n)

    def map(self, i):
        return np.ctypeslib.as_array(self.L.nw_map(i), (self.ny, self.nx))

    def rho(self):
        return self.field(0) + self.r[:, None, None]

    def full(self):
        return self.field(4) + (self.r * self.t)[:, None, None]

    def theta(self):
        return self.full() / self.rho() / (1 + 461.6 / 287 * self.q(0) / self.rho())


def humid(z):
    s = (np.minimum(z, 12e3) / 12e3) ** 1.25
    return np.where(z < 12e3, 300 + 43 * s, 343 * np.exp(9.81 * (z - 12e3) / (1004.5 * 213))), 0.0165 * np.exp(-((z / 3200) ** 1.1)), 2e-3 * np.minimum(z, 8e3), 0 * z


def test_water_and_charge_are_conserved_and_lightning_strikes(lib):
    r = Run(lib, (16, 16, 40), (64e3, 64e3, 2e4), 7.5, humid, ICE=1, ELEC=1, BUB=4)
    water = lambda: sum(r.q(n).sum() for n in range(6)) * r.vol + r.map(0).sum() * r.area
    w0 = water()
    lib.nw_step(480)
    charge = sum(r.q(6 + n).sum() for n in range(5)) * r.vol + r.map(6).sum() * r.area
    size = sum(np.abs(r.q(6 + n)).sum() for n in range(5)) * r.vol
    assert abs(water() / w0 - 1) < 1e-12
    assert size > 100 and abs(charge) < 1e-10 * size             # hundreds of coulombs separated, none created
    assert lib.nw_heat(9) > 0 and 3e4 < lib.nw_emax() < 1e6
    assert min(float(r.q(n).min()) for n in range(6)) > -1e-15
    net = sum(r.q(6 + n) for n in range(5)).sum((1, 2))
    assert (net * np.arange(40)).sum() > 0                         # positive charge above negative


def test_phase_changes_conserve_energy(lib):
    r, rng = Run(lib, (8, 8, 40), (32e3, 32e3, 2e4), 5, humid, ICE=1, ELEC=1), np.random.default_rng(0)
    for n in range(6):
        r.q(n)[...] = r.rho() * (r.q(0) / r.rho() * rng.uniform(0.5, 1.3, (40, 8, 8)) if n == 0 else rng.uniform(0, 3e-3, (40, 8, 8)) * (rng.random((40, 8, 8)) < 0.6))
    pi = (287 * r.full() / 1e5) ** (287 / 717.5)                   # pressure is held during the phase changes
    energy = lambda: float((r.rho() * (1004.5 * r.theta() * pi) + 2.5e6 * r.q(0) - 3.34e5 * sum(r.q(n) for n in (3, 4, 5))).sum())
    e0 = energy()
    lib.nw_only(0)
    assert abs((energy() - r.map(9).sum() * r.area / r.vol * 3.34e5) / e0 - 1) < 1e-12


def test_electric_field_matches_an_exact_solution(lib):
    r = Run(lib, (32, 32, 80), (64e3, 64e3, 2e4), 1, humid, ICE=1, ELEC=1)
    z, x, k, m = (np.arange(80) + 0.5) * 250, (np.arange(32) + 0.5) * 2e3, 2 * np.pi * 2 / 64e3, np.pi / 2e4
    q = 1e-9 * np.sin(m * z)[:, None, None] * np.cos(k * x)[None, None, :] * np.ones((1, 32, 1))
    r.q(6)[...] = q
    lib.nw_poisson()
    exact = q / 8.854e-12 / (k * k + m * m)
    assert np.abs(np.ctypeslib.as_array(lib.nw_phi(), (80, 32, 32)) - exact).max() < 0.01 * np.abs(exact).max()


def test_sun_height(lib):
    height = lambda *a: math.degrees(math.asin(lib.nw_cosz(*a)))
    assert abs(height(17.4, 172, 12) - 83.95) < 0.1                # 90 - (23.45 - 17.4)
    assert abs(height(51.5, 355, 12) - 15.05) < 0.1
    assert lib.nw_cosz(51.5, 355, 7) == 0


def test_ozone_settles_at_its_balance_with_sunlight(lib):
    r = Run(lib, (8, 8, 20), (32e3, 32e3, 1e4), 5, lambda z: (300 + 3e-3 * z, 0 * z + 1e-6, 0 * z, 0 * z), CHEM=1, SUN=1, LAT=17, DAY=172, HOUR=12, O3=40)
    r.q(4)[...], r.q(5)[...] = 2e-7, 1e-7
    before = sum(r.q(3 + n)[2:].sum() for n in (1, 2, 4))
    for _ in range(400):
        lib.nw_only(2)
    no, no2, o3 = (r.q(3 + n)[5, 3, 3] for n in (1, 2, 3))
    T, cz = r.p[5] / (287 * r.r[5]), lib.nw_cosz(17, 172, 12.55)
    assert abs(1.67e-2 * math.exp(-0.575 / cz) * no2 / (3e-12 * math.exp(-1500 / T) * 6.022e17 * no * o3) - 1) < 0.01
    assert abs(sum(r.q(3 + n)[2:].sum() for n in (1, 2, 4)) / before - 1) < 1e-12


@pytest.mark.skipif(not shutil.which("node"), reason="no node")
def test_ingredients_and_attribution():
    js = """
const W = await import(process.argv[2] + "world.js"), P = await import(process.argv[2] + "plan.js");
const a = W.table(W.typicalStorm(30, 14), 1e5); a.forEach(x => x.v = 3 * Math.sin(x.z / 2000)); const g = W.ingredients(a);
const v = Array.from({ length: 16 }, (_, i) => Math.sin(i * 7.3) * 10), s = P.shapley(4, v), all = {};
for (const n of Object.keys(P.EXPERIMENTS)) { const t = P.EXPERIMENTS[n].kind === "full" ? P.techDefaults(n) : undefined, c = P.cases(n, P.defaults(n), t), k = P.configure(n, P.EXPERIMENTS[n].spacings[0], P.defaults(n), false, t); all[n] = [c.runs.length === 2 ** c.factors.length, Math.abs(k.steps * k.cfg.dt / 60 / P.EXPERIMENTS[n].minutes - 1) < .02, k.steps % 1 === 0 && k.every % 1 === 0]; }
console.log(JSON.stringify({ g: { cape: g.cape, shear: g.shear, srh: g.srh, pw: g.pw }, sum: s.reduce((a, b) => a + b, 0) - (v[15] - v[0]), all }));"""
    r = subprocess.run(["node", "--input-type=module", "-", (ROOT / "web").as_uri() + "/"], input=js, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    # MetPy 1.7.1 for the same sounding: 2039 J/kg, 30.0 m/s, 160 m2/s2, 46.1 mm
    assert abs(o["g"]["cape"] / 2039 - 1) < 0.03 and abs(o["g"]["shear"] - 30.0) < 0.3 and abs(o["g"]["srh"] - 160) < 8 and abs(o["g"]["pw"] - 46.1) < 0.3
    assert abs(o["sum"]) < 1e-9
    assert all(all(x) for x in o["all"].values()), o["all"]
