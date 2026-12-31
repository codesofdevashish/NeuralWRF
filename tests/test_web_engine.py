"""The website's engine must give the same answers as the PyTorch model, and its files must hang together."""
import ctypes as C
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from neuralwrf import cases
from neuralwrf.closures import ConstantK, NeuralMixedClosure
from neuralwrf.dynamics import Dycore, DynamicsOptions
from neuralwrf.grid import Grid
from neuralwrf.physics import Kessler
from neuralwrf.simulation import Model

WEB = Path(__file__).resolve().parents[1] / "web"
CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    if not CC:
        pytest.skip("no C compiler")
    so = tmp_path_factory.mktemp("web") / "core.so"
    subprocess.run([CC, "-O2", "-shared", "-fPIC", "-Dreal=double", "-o", str(so), str(WEB / "engine/core.c"), "-lm"], check=True)
    L = C.CDLL(str(so))
    for f in (L.nw_field, L.nw_rain, L.nw_weights):
        f.restype = C.POINTER(C.c_double)
    L.nw_init.argtypes = [C.c_int] * 4 + [C.c_double] * 9 + [C.c_int] * 2
    return L


def field(L, f, shape):
    nk, ny, nx = shape
    sy, sz, hy = (L.nw_layout(i) for i in range(3))
    return np.ctypeslib.as_array(L.nw_field(f), (sz * nk,)).reshape(nk, -1, sy)[:, hy:hy + ny, 3:3 + nx]


def assert_same(L, s, tol):
    fields = [s.rho_p, s.U, s.V, s.W, s.Th_p, *([s.Q[:, i] for i in range(3)] if s.Q is not None and s.Q.shape[1] else [])]
    for f, t in enumerate(fields):
        b = t[0].numpy()
        assert np.abs(field(L, f, b.shape) - b).max() <= tol * np.abs(b).max() + 1e-12, f"field {f}"


@pytest.mark.parametrize("neural", [False, True])
def test_outflow_matches_pytorch(lib, neural):
    g = Grid.uniform(128, 1, 16, 51200.0, 1000.0, 6400.0, dtype=torch.float64)
    b, s = cases.density_current(g)
    m = Model(Dycore(g, b), NeuralMixedClosure.load().double().requires_grad_(False), closure_interval=4) if neural else Model(Dycore(g, b), ConstantK(75.0))
    assert lib.nw_init(0, 128, 1, 16, 51200.0, 1000.0, 6400.0, 4.0, -15.0, 0.0, 0.0, 75.0, 75.0, int(neural), 4 if neural else 1) == 0
    if neural:
        w = np.fromfile(WEB / "engine/weights.bin", "<f4")
        np.ctypeslib.as_array(lib.nw_weights(), (w.size,))[:] = w
    with torch.no_grad():
        for _ in range(60):
            s = m.step(s, 4.0)
    lib.nw_step(60)
    assert_same(lib, s, 1e-10)


def test_storm_with_rain_matches_pytorch(lib):
    g = Grid.uniform(20, 16, 20, 40e3, 32e3, 20e3, dtype=torch.float64)
    b, s = cases.supercell(g)
    m = Model(Dycore(g, b, DynamicsOptions(n_water=3)), ConstantK(500.0, K_scalar=1500.0, relative_to_base_wind=True), Kessler())
    assert lib.nw_init(1, 20, 16, 20, 40e3, 32e3, 20e3, 10.0, 3.0, 30.0, 0.014, 500.0, 1500.0, 0, 1) == 0
    with torch.no_grad():
        for _ in range(240):
            s = m.step(s, 10.0)
    lib.nw_step(240)
    assert float(s.rain.max()) > 0.1                     # otherwise the rain code is not tested
    assert_same(lib, s, 1e-8)
    r = s.rain[0].numpy()
    assert np.abs(np.ctypeslib.as_array(lib.nw_rain(), r.shape) - r).max() <= 1e-8 * r.max()


@pytest.mark.skipif(not shutil.which("node"), reason="no node")
def test_shipped_webassembly_passes_its_own_check():
    js = """
import fs from "node:fs";
const base = new URL(process.argv[2]);
globalThis.fetch = async u => { const b = fs.readFileSync(new URL(u)); return { ok: true, json: async () => JSON.parse(b), arrayBuffer: async () => b.buffer.slice(b.byteOffset, b.byteOffset + b.length) }; };
const { loadCpu, CpuEngine } = await import(new URL("cpu.js", base)), { loadKey, compare, config } = await import(new URL("check.js", base));
await loadCpu(base); const key = await loadKey(base), out = {};
for (const n of ["storm", "outflow"]) out[n] = await compare(new CpuEngine(config(key[n].init)), n);
console.log(JSON.stringify(out));"""
    r = subprocess.run(["node", "--input-type=module", "-", (WEB / "engine").as_uri() + "/"], input=js, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["storm"]["ok"] and out["outflow"]["ok"], out


def test_offline_list_and_links_point_at_real_files():
    listed = re.search(r"FILES = \[(.*?)\]", (WEB / "sw.js").read_text(), re.S).group(1)
    missing = [f for f in re.findall(r'"([^"]+)"', listed) if f != "./" and not (WEB / f).is_file()]
    html = (WEB / "index.html").read_text()
    missing += [f for f in re.findall(r'(?:src|href)="([^"#:]+)"', html) if not (WEB / f).is_file()]
    assert not missing


def test_page_ids_exist():
    html, js = (WEB / "index.html").read_text(), (WEB / "site.js").read_text()
    used = set(re.findall(r'(?:\$|show)\("(\w+)"', js))
    assert used <= set(re.findall(r'id="(\w+)"', html))


def test_website_carries_the_licence():
    assert (WEB / "LICENSE.txt").read_text() == (WEB.parent / "LICENSE").read_text()
