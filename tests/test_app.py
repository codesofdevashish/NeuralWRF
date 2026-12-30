import copy
import http.client
import json
import time

import pytest

from neuralwrf import config
from neuralwrf.app import planner as P
from neuralwrf.app import selftest

GB = 2 ** 30


def device(name, storm, ok=True, vram=None, double=True):
    t = [[10240, storm * 0.5], [163840, storm], [655360, storm]]
    s = [[2048, storm * 0.3], [131072, storm]]
    d = dict(device=name, name=name, ok=ok, checks=dict(double=double, error=1e-5, error_limit=1e-4), threads={},
             speed=dict(storm=t, slice=s, slice_neural=s, **({"slice_double": s} if double else {})), bytes_per_cell=650.0)
    if vram:
        d["memory_total"] = int(vram * GB)
    if not ok:
        d = dict(device=name, name=name, ok=False, reason="switched off for a test")
    return d


def machine(ram=16, *extra, cpu=1.2e6):
    return dict(devices={"cpu": device("cpu", cpu), **{d["device"]: d for d in extra}}, calibration={}, cuda_build="13.2",
                hardware=dict(ram_total=ram * GB, nvidia=[]))


def live(ram=12, disk=200, **k):
    return dict(ram_available=ram * GB, disk_free=disk * GB, **k)


def grid(plan, dx):
    return next(g for g in plan["grids"] if g["spacing"] == dx)


def state(m, l, feature):
    return next(f for f in P.features(m, l) if f["id"] == feature)


@pytest.mark.parametrize("name", list(P.EXPERIMENTS))
def test_every_offered_grid_is_a_valid_configuration(name):
    for dx in P.EXPERIMENTS[name]["spacings"]:
        config.from_dict(P.build_config(name, dx))
    for dx in P.NEURAL_SPACINGS:
        config.from_dict(P.build_config("density_current", dx, neural=True))


def test_options_outside_their_range_are_refused():
    for bad in (dict(shear=99), dict(shear=float("nan")), dict(nonsense=1)):
        with pytest.raises(ValueError):
            P.build_config("supercell", 2000, bad)
    with pytest.raises(ValueError, match="only been tested"):
        P.build_config("density_current", 100, neural=True)
    with pytest.raises(ValueError, match="not been tested"):
        P.build_config("supercell", 2000, neural=True)


def test_a_fast_card_unlocks_finer_storms():
    slow, fast = machine(), machine(16, device("cuda", 60e6, vram=8))
    a, b = (P.plan(m, live(), "supercell") for m in (slow, fast))
    assert b["picks"]["quick"] < a["picks"]["quick"]
    assert grid(b, 500)["device"] == "cuda"
    assert state(slow, live(), "gpu")["state"] == "off" and state(fast, live(), "gpu")["state"] == "on"


def test_small_problems_stay_on_the_processor_when_it_is_faster():
    card = device("cuda", 40e6, vram=8)
    card["speed"]["slice"] = [[2048, 5e4], [131072, 5e6]]
    p = P.plan(machine(16, card), live(), "density_current")
    assert grid(p, 400)["device"] == "cpu" and grid(p, 25)["device"] == "cuda"


def test_a_grid_too_big_for_the_card_moves_to_main_memory_or_is_explained():
    card = device("cuda", 60e6, vram=4)
    assert grid(P.plan(machine(32, card), live(28), "supercell"), 250)["device"] == "cpu"
    g = grid(P.plan(machine(8, card), live(5), "supercell"), 250)
    assert not g["ok"] and "Needs" in g["reason"] and "GB" in g["reason"]


def test_memory_in_use_right_now_counts():
    card = device("cuda", 60e6, vram=8)
    assert grid(P.plan(machine(8, card), live(4, gpu_free=8 * GB), "supercell"), 250)["ok"]
    assert not grid(P.plan(machine(8, card), live(4, gpu_free=2 * GB), "supercell"), 250)["ok"]


def test_a_small_laptop_is_limited_but_never_empty():
    m, l = machine(4, cpu=3e5), live(1.35, 20)
    assert state(m, l, "slices")["state"] != "off"
    assert state(m, l, "storms")["state"] == "limited"
    t = P.training(m, l)
    assert t["mode"] is None and "free memory" in t["why"]
    assert P.training(machine(8), live(5))["mode"] == "low" and P.training(machine(16), live(12))["mode"] == "standard"


def test_a_device_that_failed_its_test_is_never_used():
    m = machine(16, device("cuda", 0, ok=False))
    assert all(g["device"] == "cpu" for g in P.plan(m, live(), "supercell")["grids"] if g["ok"])
    assert state(m, live(), "gpu")["state"] == "off"


def test_double_precision_avoids_devices_without_it():
    m = machine(16, device("mps", 60e6, double=False))
    assert all(g["device"] == "cpu" for g in P.plan(m, live(), "gravity_wave")["grids"])


def test_full_disk_blocks_a_run():
    g = grid(P.plan(machine(), live(disk=1.2), "supercell"), 500)
    assert not g["ok"] and "disk" in g["reason"]
    assert "disk space" in state(machine(), live(disk=1.2), "storms")["why"]


def test_estimates_learn_from_finished_runs():
    m = machine()
    before = grid(P.plan(m, live(), "supercell"), 1000)["seconds"]
    for _ in range(6):
        P.calibrate(m, "cpu", "storm", grid(P.plan(m, live(), "supercell"), 1000)["seconds"], 2 * before)
    assert grid(P.plan(m, live(), "supercell"), 1000)["seconds"] == pytest.approx(2 * before, rel=0.1)


# ------------------------------------------------------------------ server
@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURALWRF_HOME", str(tmp_path))
    from neuralwrf.app import server
    from neuralwrf.app.probe import probe
    m = machine(16)
    m.update(format=selftest.FORMAT, fingerprint=selftest.fingerprint(probe()), tested=0, took=1, torch="x", busy=False, hardware=probe())
    selftest.save_profile(m)
    a = server.App()
    s = server.serve(a)
    a.port = s.server_address[1]
    yield a
    s.shutdown()


def ask(a, method, path, body=None, host=None, key=True, kind="application/json"):
    c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=20)
    h = {"Host": host or f"127.0.0.1:{a.port}", "Content-Type": kind}
    if key:
        h["Cookie"] = f"nw={a.key}"
    c.request(method, path, None if body is None else json.dumps(body), h)
    r = c.getresponse()
    t = r.read()
    try:
        return r.status, json.loads(t)
    except ValueError:
        return r.status, t


def test_only_the_window_with_the_key_is_answered(app):
    assert ask(app, "GET", "/api/state")[0] == 200
    assert ask(app, "GET", "/api/state", key=False)[0] == 403
    assert ask(app, "GET", "/api/state", host="evil.example")[0] == 403          # DNS rebinding
    assert ask(app, "POST", "/api/test", {}, kind="text/plain")[0] == 403         # cross-site form post
    assert ask(app, "GET", "/open?key=wrong", key=False)[0] == 403
    assert ask(app, "GET", "/open?key=" + app.key, key=False)[0] == 303


@pytest.mark.parametrize("path", ["/api/runs/..", "/api/runs/..%2f..", "/../server.py", "/api/runs/x%00/log", "/api/runs/nothing/log"])
def test_paths_cannot_leave_the_runs_folder(app, path):
    assert ask(app, "GET", path)[0] in (400, 404)


def test_bad_requests_get_a_readable_answer(app):
    code, r = ask(app, "POST", "/api/start", dict(experiment="supercell", spacing=2000, params=dict(shear=500)))
    assert code == 400 and "Wind shear must lie between" in r["error"]
    assert ask(app, "POST", "/api/start", dict(experiment="nope", spacing=2000))[0] == 400
    assert ask(app, "POST", "/api/start", dict(experiment="supercell", spacing=123))[0] == 400


def _wait(app, rid, want, t=90):
    end = time.time() + t
    while time.time() < end:
        r = ask(app, "GET", f"/api/runs/{rid}")[1]
        if r["status"] in want:
            return r
        time.sleep(0.2)
    raise AssertionError(f"still {r}")


def test_run_stop_continue_and_browse(app):
    """The whole life of a run through the interface, with an exact continuation."""
    import torch
    from neuralwrf.app.paths import runs_dir
    start = dict(experiment="density_current", spacing=200, params={}, neural=False)
    ref = ask(app, "POST", "/api/start", start)[1]["id"]
    assert ask(app, "POST", "/api/start", start)[0] == 400                        # one at a time
    assert ask(app, "POST", f"/api/runs/{ref}/delete", {})[0] == 400
    _wait(app, ref, {"completed"})
    rid = ask(app, "POST", "/api/start", start)[1]["id"]
    end = time.time() + 60
    while time.time() < end and len(ask(app, "GET", f"/api/runs/{rid}/frames")[1]["frames"]) < 4:
        time.sleep(0.02)
    ask(app, "POST", f"/api/runs/{rid}/stop", {})
    r = _wait(app, rid, {"stopped"})
    assert r["can_resume"]
    assert ask(app, "POST", f"/api/runs/{rid}/resume", {})[0] == 200
    r = _wait(app, rid, {"completed"})
    a, b = (torch.load(next((runs_dir() / x).glob("restart_0*.pt")), weights_only=True)["state"] for x in (ref, rid))
    assert all(torch.equal(a[k], b[k]) for k in a)
    fa, fb = (ask(app, "GET", f"/api/runs/{x}/frames")[1]["frames"] for x in (ref, rid))
    assert [f["time"] for f in fa] == [f["time"] for f in fb] == [60.0 * i for i in range(16)]
    import netCDF4
    with netCDF4.Dataset(runs_dir() / ref / "output.nc") as x, netCDF4.Dataset(runs_dir() / rid / "output.nc") as y:
        assert (x["time"][:] == y["time"][:]).all() and (x["w"][:] == y["w"][:]).all()
    f = ask(app, "GET", f"/api/runs/{rid}/frame/{fb[-1]['step']}")[1]
    assert set(f) == {"theta", "w"}
    assert len(ask(app, "GET", f"/api/runs/{rid}/series")[1]["time"]) == 45
    assert ask(app, "POST", f"/api/runs/{rid}/delete", {})[0] == 200 and ask(app, "GET", f"/api/runs/{rid}")[0] == 404


def test_a_killed_run_is_reported_as_cut_off(app):
    rid = ask(app, "POST", "/api/start", dict(experiment="density_current", spacing=100, params={}, neural=False))[1]["id"]
    end = time.time() + 60
    while time.time() < end and "time" not in (ask(app, "GET", f"/api/runs/{rid}")[1].get("progress") or {}):
        time.sleep(0.1)
    app.jobs.proc.kill()
    r = _wait(app, rid, {"interrupted"})
    assert not r["can_resume"]                                                     # it had not saved a state yet


def test_running_out_of_memory_is_explained(tmp_path, monkeypatch):
    import torch
    from neuralwrf import simulation
    cfg = config.from_dict(P.build_config("density_current", 400))
    monkeypatch.setattr(simulation.Model, "step", lambda *a: (_ for _ in ()).throw(RuntimeError("CUDA out of memory. Tried to allocate")))
    with pytest.raises(RuntimeError):
        simulation.run(cfg, tmp_path, log=lambda *_: None)
    m = json.loads((tmp_path / "manifest.json").read_text())
    assert m["status"] == "failed" and m["failure_kind"] == "out_of_memory" and "coarser" in m["failure"]
