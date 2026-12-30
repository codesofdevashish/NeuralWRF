"""NeuralWRF installer. Standard library only; run by the start files next to this folder.

It makes a private Python environment for the current user, picks the PyTorch build that fits the graphics
card, *checks that the build really works on this computer*, falls back if it does not, and adds a shortcut.
Nothing outside the user's own folders is touched and no administrator rights are needed.

    python installer/install.py              install or update
    python installer/install.py --uninstall  remove the program, keep the results
"""
import argparse
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parent.parent
MIN_PY, MAX_PY = (3, 10), (3, 14)
INDEX = "https://download.pytorch.org/whl/"
WIN, MAC = sys.platform == "win32", sys.platform == "darwin"


def app_dir():
    if os.environ.get("NEURALWRF_INSTALL_DIR"):
        return Path(os.environ["NEURALWRF_INSTALL_DIR"])
    if WIN and "windowsapps" in (sys.base_prefix + sys.executable).lower():
        return Path.home() / ".neuralwrf"                # Python from the Microsoft Store redirects writes to AppData
    if WIN:
        return Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData/Local"))) / "NeuralWRF"
    if MAC:
        return Path.home() / "Library/Application Support/NeuralWRF"
    return Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local/share"))) / "neuralwrf"


class Problem(Exception):
    """Something the user can act on."""


# ------------------------------------------------------------------ choosing PyTorch
def version_tuple(text):
    out = []
    for part in str(text).split("."):
        digits = "".join(c for c in part if c.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out) or (0,)


def choose_torch(system, gpus, machine="x86_64"):
    """Builds to try, best first, as (label, pip index or None for PyPI, needs a working GPU), and advice for the user.

    Facts used (December 2026): PyTorch 2.16 on CUDA 13.2 needs driver 580 and a Turing card (compute capability 7.5)
    or newer. The CUDA 12.6 builds of earlier PyTorch versions cover cards from capability 5.0 up to 9.0 and
    driver 525 (527.41 on Windows). PyPI holds CUDA builds for Linux but only processor builds for Windows.
    """
    pypi_cpu = ("processor only", None, False)
    if system == "Darwin":
        return [("Apple", None, False)], ""
    cpu = [("processor only", INDEX + "cpu", False), pypi_cpu]
    if system == "Windows":
        cpu.reverse()
    if not gpus or machine.lower() not in ("x86_64", "amd64"):
        return cpu, ""
    cap = max(g["cap"] for g in gpus)
    driver = max(version_tuple(g["driver"]) for g in gpus)
    old_ok = driver >= ((527, 41) if system == "Windows" else (525, 60))
    builds, advice = [], ""
    if cap >= 7.5 and driver >= (580,):
        builds.append(("CUDA 13.2", INDEX + "cu132", True))
    if 5.0 <= cap < 10.0 and old_ok:
        builds.append(("CUDA 12.6, for older cards and drivers", INDEX + "cu126", True))
    if cap >= 7.5 and driver < (580,):
        advice = "Your NVIDIA driver is older than version 580. Update it from nvidia.com and run this installer again to use the newest PyTorch."
    elif 0 < cap < 5.0:
        advice = "This NVIDIA card is too old for current PyTorch builds, so NeuralWRF will use the processor."
    elif not builds:
        advice = "Update the NVIDIA driver from nvidia.com and run this installer again to use the graphics card."
    return builds + cpu, advice


def find_gpus():
    exe = shutil.which("nvidia-smi") or (r"C:\Windows\System32\nvidia-smi.exe" if WIN else "nvidia-smi")
    try:
        r = subprocess.run([exe, "--query-gpu=name,driver_version,compute_cap", "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in r.stdout.splitlines() if r.returncode == 0 else []:
        p = [x.strip() for x in line.split(",")]
        if len(p) == 3:
            try:
                cap = float(p[2])
            except ValueError:
                cap = 0.0
            gpus.append(dict(name=p[0], driver=p[1], cap=cap))
    return gpus


# ------------------------------------------------------------------ steps
def say(text):
    print(text, flush=True)


def env_python(root, windowless=False):
    return root / "env" / ("Scripts/pythonw.exe" if windowless else "Scripts/python.exe") if WIN else root / "env/bin/python"


def pip(root, *args):
    return subprocess.run([str(env_python(root)), "-m", "pip", "--disable-pip-version-check", *args]).returncode == 0


CHECK = """
import json, sys, torch
r = dict(version=torch.__version__, gpu=False, error="")
try:
    x = torch.linspace(0, 1, 64).reshape(8, 8)
    assert abs(float((x @ x).sum()) - 133.4180) < 1e-2
    r["cpu"] = True
    if torch.cuda.is_available():
        y = x.cuda()
        r["gpu"] = abs(float((y @ y).sum()) - 133.4180) < 1e-2
except Exception as e:
    r["error"] = str(e)[:300]
print(json.dumps(r))
"""


def check_torch(root):
    """Do real arithmetic with the installed build. Returns None if there is none or it does not start."""
    try:
        r = subprocess.run([str(env_python(root)), "-c", CHECK], capture_output=True, text=True, timeout=300)
        out = json.loads(r.stdout.strip().splitlines()[-1])
        return out if out.get("cpu") else None
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def install_torch(root, builds):
    """Leave a build that already works; otherwise go down the list until one passes the check."""
    have = check_torch(root)
    if have and (have["gpu"] or not builds[0][2]):
        say("  PyTorch %s is already installed and works." % have["version"])
        return have
    for label, index, wants_gpu in builds:
        if check_torch(root) is not None and wants_gpu is False:
            say("  Keeping the PyTorch that is installed; it works on the processor.")
            return check_torch(root)
        say("  Downloading PyTorch, %s build. This can take several minutes." % label)
        if subprocess.run([str(env_python(root)), "-m", "pip", "show", "-q", "torch"], capture_output=True).returncode == 0:
            pip(root, "uninstall", "-y", "-q", "torch")
        if not pip(root, "install", "--progress-bar", "on", "torch>=2.2", *(["--index-url", index] if index else [])):
            say("  That build is not available here. Trying the next one.")
            continue
        got = check_torch(root)
        if got and (got["gpu"] or not wants_gpu):
            say("  PyTorch %s works%s." % (got["version"], " on the graphics card" if got["gpu"] else ""))
            return got
        say("  It installed but does not work on this %s. Trying the next one." % ("graphics card" if wants_gpu else "computer"))
    raise Problem("No PyTorch build could be installed. Check the internet connection and the free disk space, then run this again.")


def make_env(root):
    if env_python(root).exists() and subprocess.run([str(env_python(root)), "-m", "pip", "--version"], capture_output=True).returncode == 0:
        return
    shutil.rmtree(root / "env", ignore_errors=True)
    r = subprocess.run([sys.executable, "-m", "venv", str(root / "env")], capture_output=True, text=True)
    if r.returncode:
        hint = " On Ubuntu or Debian first run: sudo apt install python3-venv" if "ensurepip" in r.stdout + r.stderr else ""
        raise Problem("Could not make the program folder %s.%s\n%s" % (root / "env", hint, (r.stderr or r.stdout).strip()[-400:]))


def install_program(root):
    """Build from a copy, so that the folder the user unpacked stays as it was."""
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "NeuralWRF"
        shutil.copytree(SOURCE, copy, ignore=shutil.ignore_patterns(".git", "build", "*.egg-info", "__pycache__", "runs", "results"))
        if not pip(root, "install", "-q", "--upgrade", str(copy)):
            raise Problem("NeuralWRF itself could not be installed. The messages above say why.")
        # the same version number may hold changed code
        if not pip(root, "install", "-q", "--force-reinstall", "--no-deps", str(copy)):
            raise Problem("NeuralWRF itself could not be installed. The messages above say why.")
    if subprocess.run([str(env_python(root)), "-m", "neuralwrf.cli", "modules"], capture_output=True).returncode:
        raise Problem("NeuralWRF was installed but does not start.")


# ------------------------------------------------------------------ shortcuts
def _powershell(script, **values):
    """Values travel as environment variables, so no path can be read as code."""
    env = dict(os.environ, **{"NW_" + k: str(v) for k, v in values.items()})
    return subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script], env=env, capture_output=True, text=True)


def shortcuts(root):
    icon = root / ("neuralwrf.ico" if WIN else "neuralwrf.png")
    shutil.copy(SOURCE / "installer" / icon.name, icon)
    shutil.copy(Path(__file__).resolve(), root / "install.py")
    base = getattr(sys, "_base_executable", None) or sys.executable
    if WIN:
        target = root / "env/Scripts/neuralwrf-app.exe"
        r = _powershell("$s=New-Object -ComObject WScript.Shell; foreach($d in 'Desktop','Programs'){"
                        "$l=$s.CreateShortcut((Join-Path $s.SpecialFolders.Item($d) 'NeuralWRF.lnk'));"
                        "$l.TargetPath=$env:NW_target;$l.IconLocation=$env:NW_icon;$l.WorkingDirectory=$env:USERPROFILE;$l.Save()}", target=target, icon=icon)
        if r.returncode:
            say("  The shortcut could not be made. Start NeuralWRF with: %s" % target)
        import winreg
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Uninstall\NeuralWRF") as k:
            for n, v in dict(DisplayName="NeuralWRF", DisplayIcon=str(icon), Publisher="NeuralWRF",
                             UninstallString='"%s" "%s" --uninstall' % (base, root / "install.py")).items():
                winreg.SetValueEx(k, n, 0, winreg.REG_SZ, v)
        return "Open NeuralWRF from the desktop or the Start menu."
    if MAC:
        app = Path.home() / "Applications/NeuralWRF.app/Contents"
        (app / "MacOS").mkdir(parents=True, exist_ok=True)
        (app / "Resources").mkdir(exist_ok=True)
        run = app / "MacOS/NeuralWRF"
        run.write_text('#!/bin/sh\nexec "%s" -m neuralwrf.app.main\n' % env_python(root))
        run.chmod(0o755)
        subprocess.run(["sips", "-s", "format", "icns", str(icon), "--out", str(app / "Resources/icon.icns")], capture_output=True)
        (app / "Info.plist").write_text('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
                                        '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n<plist version="1.0"><dict><key>CFBundleName</key><string>NeuralWRF</string>'
                                        '<key>CFBundleExecutable</key><string>NeuralWRF</string><key>CFBundleIdentifier</key><string>org.neuralwrf.app</string>'
                                        '<key>CFBundleIconFile</key><string>icon</string><key>CFBundlePackageType</key><string>APPL</string></dict></plist>\n')
        return "Open NeuralWRF from the Applications folder inside your home folder."
    menu = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local/share"))) / "applications"
    menu.mkdir(parents=True, exist_ok=True)
    q = lambda p: '"%s"' % str(p).replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$").replace("`", "\\`").replace("%", "%%")
    (menu / "neuralwrf.desktop").write_text("[Desktop Entry]\nType=Application\nName=NeuralWRF\nComment=Atmospheric model\nExec=%s -m neuralwrf.app.main\n"
                                            "Icon=%s\nTerminal=false\nCategories=Science;Education;\n" % (q(env_python(root)), icon))
    binary = Path.home() / ".local/bin/neuralwrf"
    binary.parent.mkdir(parents=True, exist_ok=True)
    if binary.is_symlink() or not binary.exists():
        binary.unlink() if binary.is_symlink() else None
        binary.symlink_to(root / "env/bin/neuralwrf")
    return "Open NeuralWRF from the applications menu, or type: neuralwrf app"


def _remove_tree(path):
    def force(func, p, _):                               # Windows marks some files read-only
        os.chmod(p, stat.S_IWRITE)
        func(p)
    shutil.rmtree(path, **{"onexc" if sys.version_info >= (3, 12) else "onerror": force})


def uninstall(root):
    if not (root / "env").exists() and not (root / "install.py").exists():
        raise Problem("NeuralWRF is not installed in %s." % root)
    if WIN:
        _powershell("$s=New-Object -ComObject WScript.Shell; foreach($d in 'Desktop','Programs'){"
                    "Remove-Item -ErrorAction SilentlyContinue (Join-Path $s.SpecialFolders.Item($d) 'NeuralWRF.lnk')}")
        import winreg
        try:
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Uninstall\NeuralWRF")
        except OSError:
            pass
    elif MAC:
        shutil.rmtree(Path.home() / "Applications/NeuralWRF.app", ignore_errors=True)
    else:
        (Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local/share"))) / "applications/neuralwrf.desktop").unlink(missing_ok=True)
        b = Path.home() / ".local/bin/neuralwrf"
        if b.is_symlink() and str(root) in os.readlink(b):
            b.unlink()
        shutil.rmtree(Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))) / "neuralwrf", ignore_errors=True)
    try:                                                 # only what the installer made; never the whole folder
        _remove_tree(root / "env")
    except OSError as e:
        raise Problem("Close NeuralWRF first, then uninstall again. (%s)" % e)
    for n in ("settings", "neuralwrf.ico", "neuralwrf.png", "install.py"):
        p = root / n
        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
    try:
        root.rmdir()
    except OSError:
        pass
    say("NeuralWRF is removed. Your results are still in %s." % (Path.home() / "NeuralWRF"))


# ------------------------------------------------------------------ main
def install(root, launch):
    v = sys.version_info[:2]
    if not MIN_PY <= v <= MAX_PY:
        raise Problem("Python %d.%d cannot be used. Install Python 3.13 from python.org, then run this again." % v)
    if sys.maxsize < 2 ** 32:
        raise Problem("This is a 32-bit Python. Install the 64-bit version from python.org, then run this again.")
    root.mkdir(parents=True, exist_ok=True)
    say("\nNeuralWRF installer\n\n1 of 4  Looking at this computer")
    gpus = find_gpus()
    say("  %s %s, Python %s" % (platform.system(), platform.release(), platform.python_version()))
    for g in gpus:
        say("  NVIDIA graphics card: %s, driver %s" % (g["name"], g["driver"]))
    if not gpus and not MAC:
        say("  No NVIDIA graphics card found")
    builds, advice = choose_torch(platform.system(), gpus, platform.machine())
    need = 12 if builds[0][2] or sys.platform.startswith("linux") else 3
    free = shutil.disk_usage(root).free / 2 ** 30
    if free < need and not env_python(root).exists():
        raise Problem("%.0f GB of free disk space is needed and %.1f GB is free." % (need, free))
    if advice:
        say("  " + advice)
    say("\n2 of 4  Setting up PyTorch, the calculation engine")
    make_env(root)
    pip(root, "install", "-q", "--upgrade", "pip")
    install_torch(root, builds)
    say("\n3 of 4  Installing NeuralWRF")
    install_program(root)
    say("\n4 of 4  Adding shortcuts")
    done = shortcuts(root)
    say("\nNeuralWRF is ready. %s\nThe first time it opens, it tests this computer for about a minute.\n" % done)
    if launch:
        how = dict(creationflags=0x00000008) if WIN else dict(start_new_session=True)
        subprocess.Popen([str(env_python(root, WIN)), "-m", "neuralwrf.app.main"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, cwd=str(Path.home()), **how)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--uninstall", action="store_true")
    a.add_argument("--no-launch", action="store_true")
    o = a.parse_args()
    try:
        uninstall(app_dir()) if o.uninstall else install(app_dir(), not o.no_launch)
        return 0
    except Problem as e:
        say("\nStopped: %s" % e)
    except KeyboardInterrupt:
        say("\nStopped. Run the installer again to continue.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
