"""The stress tests of tests/web_stress.mjs, with the limits that they must keep. They run the website's own engine in Node."""
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
spec = importlib.util.spec_from_file_location("make_example_data", ROOT / "scripts" / "make_example_data.py")
made = importlib.util.module_from_spec(spec)
spec.loader.exec_module(made)


@pytest.fixture(scope="session")
def data(tmp_path_factory):
    from netCDF4 import Dataset
    d = tmp_path_factory.mktemp("files")
    made.era5(d / "era.nc", hours=(0, 6, 12), step=0.5, packed=False)
    made.era5(d / "era4.nc", hours=(0, 6, 12), step=0.5, fmt="NETCDF4", surface=d / "sfc4.nc")
    made.wrfout(d / "wrf4.nc")
    shutil.copy(d / "era.nc", d / "holes.nc")
    with Dataset(d / "holes.nc", "a") as f:
        f["t"][:, :, 10:35, 10:35] = np.nan
    return d


def run(name, folder="."):
    r = subprocess.run(["node", str(ROOT / "tests" / "web_stress.mjs"), name, str(folder)], capture_output=True, text=True)
    lines = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
    assert lines, r.stderr[-800:]
    out = json.loads(lines[-1][7:])
    assert "crashed" not in out, out
    return out


def test_broken_files_get_a_plain_sentence(data):
    r = run("broken", data)
    assert "accepted" not in r.values()
    assert all(len(v) > 15 and "undefined" not in v and "null" not in v for v in r.values()), r


def test_cyclone_from_files_keeps_its_strength_and_drifts_with_the_air(data):
    for name, r in run("files", data).items():
        assert r["ok"] and abs(r["end"] - r["start"]) < 3, name                        # hPa over the run
        assert 4 < -r["west"] < 7 and 0 < r["north"] < 3, name                         # 5 m/s of steering, plus the known slow drift to the north-west


def test_cut_out_changes_no_number(data, tmp_path):
    from netCDF4 import Dataset
    from neuralwrf.website import cut_out
    cut_out(data / "era4.nc", tmp_path / "cut.nc", (15, 88, 500, 400))
    with Dataset(data / "era4.nc") as a, Dataset(tmp_path / "cut.nc") as b:
        assert b["t"].shape[2] < a["t"].shape[2]
        i, j = (np.isin(a[n][:], b[n][:]) for n in ("latitude", "longitude"))
        for v in ("t", "q", "u", "v"):
            assert np.array_equal(np.asarray(a[v][:])[..., i, :][..., j], np.asarray(b[v][:]))


def test_local_site_needs_its_key_and_keeps_to_its_folders(data):
    import http.client
    from neuralwrf.website import Site, serve
    app = Site([str(data / "era*.nc")])
    s = serve(app)
    port = s.server_address[1]

    def get(path, **headers):
        c = http.client.HTTPConnection("127.0.0.1", port); c.request("GET", path, headers=headers); r = c.getresponse(); body = r.read(); c.close()
        return r.status, body

    ok = dict(Cookie=f"nwsite={app.key}")
    try:
        assert get("/")[0] == 403 and get("/local.json", Cookie="nwsite=wrong")[0] == 403 and get("/", **ok, Host="evil.example")[0] == 403
        assert get("/open?key=wrong")[0] == 403 and get(f"/open?key={app.key}")[0] == 303
        assert b'name="local"' in get("/", **ok)[1] and len(json.loads(get("/local.json", **ok)[1])["files"]) == 2
        assert get("/files/1.nc", **ok)[1][:3] == b"CDF"
        assert all(get(p, **ok)[0] == 404 for p in ("/../pyproject.toml", "/%2e%2e/pyproject.toml", "/files/../../x", "/files/%2e%2e/%2e%2e/etc/passwd", "//etc/passwd"))
    finally:
        s.shutdown(); app.close()


@pytest.mark.slow
def test_still_air_stays_still():
    r = run("rest")
    assert r["w"] < 0.005 and r["u"] < 0.05                                              # m/s after six hours


@pytest.mark.slow
def test_a_continued_run_equals_the_unbroken_one():
    assert set(run("restart").values()) == {0}


@pytest.mark.slow
def test_mirror_and_conservation():
    assert run("mirror")["difference"] < 0.02
    r = run("closed")
    assert abs(r["air"]) < 1e-8 and abs(r["water"]) < 1e-5 and r["wmax"] > 15


@pytest.mark.slow
def test_odd_grids_and_own_steps():
    r = run("shapes")
    assert all(v["ok"] for v in r.values()), r
    assert r["750 m, 37 x 61, lightning"]["size"][:2] == [37, 61] and r["own step 6 s"]["dt"] == 6


@pytest.mark.slow
def test_every_slider_at_both_ends():
    assert all(v["ok"] and v["courant"] < 1.6 for v in run("corners").values())


def test_offline_helper_names_files_that_exist():
    import re
    s = (ROOT / "web" / "sw.js").read_text()
    files = re.findall(r'"([^"]+)"', s[s.index("FILES = ["):s.index("];")])
    assert s.count("caches.open(CACHE)") == 2 and len(files) > 20
    assert all((ROOT / "web" / f).exists() for f in files)
