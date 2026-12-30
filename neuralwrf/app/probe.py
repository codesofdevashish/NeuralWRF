"""What is in this computer. Standard library and psutil only; never raises."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys

import psutil

from .paths import runs_dir

_QUIET = {"creationflags": 0x08000000} if sys.platform == "win32" else {}      # no console window flashes


def _out(cmd, timeout=10):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **_QUIET)
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def cpu_name() -> str:
    try:
        if sys.platform == "win32":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        if sys.platform == "darwin":
            return _out(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor()
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "Processor"


def nvidia_gpus() -> list[dict]:
    """GPUs as the NVIDIA driver reports them, whether or not PyTorch can use them."""
    exe = shutil.which("nvidia-smi") or (r"C:\Windows\System32\nvidia-smi.exe" if sys.platform == "win32" else "nvidia-smi")
    gpus = []
    for line in _out([exe, "--query-gpu=name,memory.total,driver_version,compute_cap", "--format=csv,noheader,nounits"]).splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 4:
            try:
                gpus.append(dict(name=p[0], memory_mb=float(p[1]), driver=p[2], compute_capability=float(p[3])))
            except ValueError:
                gpus.append(dict(name=p[0], memory_mb=0.0, driver=p[2], compute_capability=0.0))
    return gpus


def live() -> dict:
    """The part that changes from minute to minute."""
    m = psutil.virtual_memory()
    try:
        b = psutil.sensors_battery()
    except (AttributeError, NotImplementedError, OSError):
        b = None
    return dict(ram_available=int(m.available), disk_free=int(shutil.disk_usage(runs_dir()).free),
                on_battery=bool(b is not None and b.power_plugged is False), battery_percent=None if b is None else round(b.percent))


def probe() -> dict:
    return dict(os=f"{platform.system()} {platform.release()}", machine=platform.machine(), cpu=cpu_name(),
                cores=psutil.cpu_count(logical=False) or os.cpu_count() or 1, threads=os.cpu_count() or 1,
                ram_total=int(psutil.virtual_memory().total), nvidia=nvidia_gpus(), python=platform.python_version(), **live())
