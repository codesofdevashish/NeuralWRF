"""Start the application, or bring back the one that is already running."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

import psutil

from .paths import config_dir
from .server import IDLE_EXIT_S, App, serve


def _browsers():
    """Browsers that can show a page as a plain application window."""
    if sys.platform == "win32":
        roots = [os.environ.get(k) for k in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")]
        for tail in (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe",
                     r"BraveSoftware\Brave-Browser\Application\brave.exe"):
            yield from (str(Path(r) / tail) for r in roots if r)
    elif sys.platform == "darwin":
        for n in ("Google Chrome", "Microsoft Edge", "Brave Browser", "Chromium"):
            yield f"/Applications/{n}.app/Contents/MacOS/{n}"
    else:
        for n in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge", "brave-browser"):
            if p := shutil.which(n):
                yield p


def open_window(url: str) -> None:
    for exe in _browsers():
        if Path(exe).exists():
            try:
                subprocess.Popen([exe, f"--app={url}", "--window-size=1240,860"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 start_new_session=sys.platform != "win32")
                return
            except OSError:
                continue
    webbrowser.open(url)


def _existing(lock: Path):
    """Address of a live instance, if there is one."""
    try:
        d = json.loads(lock.read_text())
        if not psutil.pid_exists(d["pid"]):
            return None
        req = urllib.request.Request(f"http://127.0.0.1:{d['port']}/api/state", headers={"Cookie": f"nw={d['key']}"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if "version" in json.loads(opener.open(req, timeout=3).read()):
            return f"http://127.0.0.1:{d['port']}/open?key={d['key']}"
    except (OSError, ValueError, KeyError):
        pass
    return None


def main(argv=None) -> int:
    a = argparse.ArgumentParser("neuralwrf-app")
    a.add_argument("--no-window", action="store_true")
    o = a.parse_args(argv)
    lock = config_dir() / "app.lock"
    if url := _existing(lock):
        print(url) if o.no_window else open_window(url)
        return 0
    app = App()
    server = serve(app)
    port = server.server_address[1]
    fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)       # the key must not be readable by other users
    with os.fdopen(fd, "w") as f:
        json.dump(dict(pid=os.getpid(), port=port, key=app.key), f)
    url = f"http://127.0.0.1:{port}/open?key={app.key}"
    if o.no_window:
        print(url, flush=True)
    else:
        open_window(url)
    try:
        while not app.closing.wait(2.0):
            busy = app.test["running"] or app.jobs.running()
            if not o.no_window and not busy and time.time() - app.last_seen > IDLE_EXIT_S:
                break
    except KeyboardInterrupt:
        pass
    time.sleep(0.3)
    server.shutdown()
    lock.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
