import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("nw_install", ROOT / "installer/install.py")
I = importlib.util.module_from_spec(spec)
spec.loader.exec_module(I)


def gpu(cap, driver):
    return [dict(name="card", driver=driver, cap=cap)]


@pytest.mark.parametrize("system, gpus, first, says", [
    ("Windows", gpu(8.9, "591.44"), "cu132", ""),                      # RTX 40, current driver
    ("Windows", gpu(7.5, "580.88"), "cu132", ""),                      # GTX 1650
    ("Windows", gpu(6.1, "580.88"), "cu126", ""),                      # GTX 1060: dropped by the new builds
    ("Windows", gpu(8.6, "551.23"), "cu126", "driver is older"),       # RTX 30, old driver
    ("Windows", gpu(12.0, "576.02"), None, "driver is older"),         # RTX 50 cannot use the old build
    ("Windows", gpu(8.6, "511.65"), None, "driver is older"),
    ("Windows", gpu(3.5, "474.11"), None, "too old"),
    ("Linux", gpu(12.0, "580.65.06"), "cu132", ""),
    ("Linux", gpu(7.0, "535.183.01"), "cu126", ""),                    # V100
    ("Linux", [], "cpu", ""),
    ("Windows", [], None, ""),
    ("Darwin", [], None, ""),
])
def test_torch_build_follows_card_and_driver(system, gpus, first, says):
    builds, advice = I.choose_torch(system, gpus)
    index = builds[0][1]
    assert (index is None and first is None) or index == I.INDEX + first
    assert says in advice
    assert builds[-1][2] is False                                       # there is always a processor-only way out


def _simulate(monkeypatch, builds, results):
    """results: what the check reports after each successful download; None = pip fails."""
    log, state, seq = [], {"now": None}, iter(results)
    monkeypatch.setattr(I.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 1))

    def pip(root, *a):
        if a[0] == "uninstall":
            state["now"] = None
            return True
        log.append(next((x.rsplit("/", 1)[-1] for x in a if x.startswith("https")), "pypi"))
        r = next(seq)
        state["now"] = r or None
        return r is not None
    monkeypatch.setattr(I, "pip", pip)
    monkeypatch.setattr(I, "check_torch", lambda root: state["now"])
    return log, lambda: I.install_torch(Path("x"), builds)


GPU, CPU = dict(version="1", gpu=True, cpu=True), dict(version="1", gpu=False, cpu=True)


def test_a_build_that_installs_but_does_not_work_is_replaced(monkeypatch):
    builds, _ = I.choose_torch("Linux", gpu(8.6, "580.1"))
    log, go = _simulate(monkeypatch, builds, [CPU, GPU])
    assert go() is GPU and log == ["cu132", "cu126"]


def test_failed_downloads_fall_through_to_the_processor(monkeypatch):
    builds, _ = I.choose_torch("Windows", gpu(8.6, "580.1"))
    log, go = _simulate(monkeypatch, builds, [None, None, CPU])
    assert go() is CPU and log == ["cu132", "cu126", "pypi"]


def test_nothing_works_is_reported(monkeypatch):
    builds, _ = I.choose_torch("Windows", [])
    _, go = _simulate(monkeypatch, builds, [None, None])
    with pytest.raises(I.Problem, match="internet"):
        go()


def test_the_arithmetic_check_accepts_a_working_torch(monkeypatch):
    monkeypatch.setattr(I, "env_python", lambda root, windowless=False: Path(sys.executable))
    assert I.check_torch(Path("x"))["cpu"]


def test_shell_start_file_is_valid():
    assert subprocess.run(["sh", "-n", str(ROOT / "install.sh")]).returncode == 0
    assert b"\r\n" in (ROOT / "Install on Windows.bat").read_bytes()


def test_store_python_does_not_install_into_redirected_folders(monkeypatch):
    monkeypatch.delenv("NEURALWRF_INSTALL_DIR", raising=False)
    monkeypatch.setattr(I, "WIN", True)
    monkeypatch.setenv("LOCALAPPDATA", "/local")
    monkeypatch.setattr(I.sys, "base_prefix", r"C:\Program Files\WindowsApps\PythonSoftwareFoundation.Python.3.13")
    assert I.app_dir() == Path.home() / ".neuralwrf"
    monkeypatch.setattr(I.sys, "base_prefix", r"C:\Python313")
    assert I.app_dir() == Path("/local/NeuralWRF")
