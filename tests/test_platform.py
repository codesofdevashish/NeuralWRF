import copy
import json
from dataclasses import replace
from pathlib import Path

import netCDF4
import pytest
import torch
import yaml

from neuralwrf import config, io
from neuralwrf.cli import main
from neuralwrf.diagnostics import ModelFailure
from neuralwrf.registry import REGISTRY, CompatibilityError, Manifest, Port, register, resolve
from neuralwrf.simulation import run

ROOT = Path(__file__).resolve().parents[1]
SMALL = dict(schema_version=1, name="t", case="density_current", grid=dict(nx=64, nz=16, lx=25600., lz=6400.),
             time=dict(dt=4.0, duration=240.0, output_interval=120.0, checkpoint_interval=120.0),
             modules={"turbulence.constant_k": {"K": 75.0}}, compute=dict(device="cpu"))
quiet = lambda *_: None


def cfg(**time):
    d = copy.deepcopy(SMALL)
    d["time"].update(time)
    return config.from_dict(d)


def test_restart_is_bitwise_identical_to_a_continuous_run(tmp_path):
    run(cfg(), tmp_path / "a", log=quiet)
    run(cfg(duration=120.0), tmp_path / "b", log=quiet)
    run(cfg(), tmp_path / "c", restart=tmp_path / "b" / "restart_0000030.pt", log=quiet)
    x, _ = io.load_checkpoint(tmp_path / "a" / "restart_0000060.pt")
    y, _ = io.load_checkpoint(tmp_path / "c" / "restart_0000060.pt")
    assert x.time == y.time
    for n, t in x.tensors().items():
        assert torch.equal(t, getattr(y, n)), n


def test_restart_is_bitwise_with_a_held_neural_closure(tmp_path):
    def c(**time):
        d = copy.deepcopy(SMALL)
        d["time"].update(time)
        d["numerics"] = {"closure_interval": 5}
        d["modules"] = {"turbulence.neural_mixed": {}}
        return config.from_dict(d)
    run(c(), tmp_path / "a", log=quiet)
    run(c(duration=120.0), tmp_path / "b", log=quiet)
    run(c(), tmp_path / "c", restart=tmp_path / "b" / "restart_0000030.pt", log=quiet)
    x, _ = io.load_checkpoint(tmp_path / "a" / "restart_0000060.pt")
    y, _ = io.load_checkpoint(tmp_path / "c" / "restart_0000060.pt")
    assert all(torch.equal(t, getattr(y, n)) for n, t in x.tensors().items())
    with pytest.raises(config.ConfigError, match="closure_interval"):
        c(checkpoint_interval=8.0)


def test_restart_refuses_a_different_configuration(tmp_path):
    run(cfg(duration=120.0), tmp_path / "b", log=quiet)
    d = copy.deepcopy(SMALL)
    d["modules"]["turbulence.constant_k"]["K"] = 10.0
    with pytest.raises(config.ConfigError):
        run(config.from_dict(d), tmp_path / "c", restart=tmp_path / "b" / "restart_0000030.pt", log=quiet)


def test_output_and_manifest_carry_metadata(tmp_path):
    run(cfg(), tmp_path, log=quiet)
    with netCDF4.Dataset(tmp_path / "output.nc") as nc:
        assert list(nc["time"][:]) == [0, 120, 240]
        assert nc["u"].dimensions == ("time", "z", "y", "xu") and nc["w"].dimensions == ("time", "zw", "y", "x")
        assert all(hasattr(v, "units") for v in nc.variables.values())
    m = json.loads((tmp_path / "manifest.json").read_text())
    assert m["status"] == "completed" and m["output_sha256"] == io.sha256(tmp_path / "output.nc")
    assert {"config", "environment", "modules", "budgets_final"} <= set(m)


def test_unstable_run_fails_fast_with_a_diagnosis(tmp_path):
    with pytest.raises(ModelFailure, match="acoustic_courant"):
        run(cfg(dt=20.0, monitor_interval=60.0), tmp_path, log=quiet)
    m = json.loads((tmp_path / "manifest.json").read_text())
    assert m["status"] == "failed" and "acoustic_substeps" in m["failure"]


@pytest.mark.parametrize("edit, message", [
    (lambda d: d.update(typo=1), "unknown key"),
    (lambda d: d["grid"].pop("nx"), "missing required"),
    (lambda d: d["grid"].update(nx="64"), "expected int"),
    (lambda d: d["time"].update(output_interval=7.0), "whole number"),
    (lambda d: d.update(schema_version=9), "schema_version"),
])
def test_bad_configurations_are_rejected(edit, message):
    d = copy.deepcopy(SMALL)
    edit(d)
    with pytest.raises(config.ConfigError, match=message):
        config.from_dict(d)


def test_shipped_configurations_pass_preflight(capsys):
    for p in sorted((ROOT / "configs").glob("*.yaml")):
        assert main(["check", str(p)]) == 0, p


def test_mismatched_microphysics_is_refused(tmp_path):
    d = yaml.safe_load((ROOT / "configs/supercell_2km.yaml").read_text())
    d["modules"].pop("microphysics.kessler")
    with pytest.raises(config.ConfigError, match="microphysics"):
        run(config.from_dict(d), tmp_path, log=quiet)


def test_registry_contracts_fail_closed():
    base = REGISTRY["turbulence.smagorinsky"]
    with pytest.raises(CompatibilityError, match="slot"):
        resolve(["turbulence.smagorinsky", "turbulence.constant_k"])
    with pytest.raises(CompatibilityError, match="unknown module"):
        resolve(["nope"])
    with pytest.raises(CompatibilityError, match="declared as"):
        register(replace(base, id="x.y", inputs=(Port("p", "hPa", "centre"),)))
    m = lambda i, **k: Manifest(i, "0.1.0", "experimental", i, lambda: None, **k)
    with pytest.raises(CompatibilityError, match="cycle"):
        resolve(["a", "b"], registry={"a": m("a", requires=["b"]), "b": m("b", requires=["a"])})
    with pytest.raises(CompatibilityError, match=">= 2.0"):
        resolve(["a", "b"], registry={"a": m("a", requires=["b >= 2.0"]), "b": m("b")})
    with pytest.raises(CompatibilityError, match="not tested"):
        resolve(["a"], precision="float16", registry={"a": m("a")})
