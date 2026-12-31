"""Local web server behind the application window. Listens on this computer only.

Access: loopback address, a Host check against DNS rebinding, and a random key that the window receives once in
its address and then carries as a strict same-site cookie. No request can name a path outside the runs folder.
"""
from __future__ import annotations

import hmac
import json
import mimetypes
import os
import secrets
import subprocess
import sys
import threading
import time
from http import cookies
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from urllib.parse import parse_qs, urlsplit

from .. import __version__
from . import planner
from .jobs import Jobs, _read
from .probe import live, probe
from .selftest import fingerprint, load_profile, run_selftest, save_profile

IDLE_EXIT_S = 240.0                 # hidden windows check in about once a minute


class App:
    def __init__(self):
        self.key = secrets.token_urlsafe(24)
        self.profile = load_profile()
        self.test = dict(running=False, stage="", error=None)
        self.jobs = Jobs(self._finished)
        self.last_seen = time.time()
        self.lock = threading.Lock()
        self.closing = threading.Event()
        self.stale = self.profile is None or self.profile["fingerprint"] != fingerprint(probe())

    # ---- self-test
    def start_test(self):
        with self.lock:
            if self.test["running"]:
                return
            if self.jobs.running():
                raise RuntimeError("Wait for the current calculation: it would make the timings wrong.")
            self.test = dict(running=True, stage="Starting", error=None)
        threading.Thread(target=self._test, daemon=True).start()

    def _test(self):
        old = self.profile
        try:
            p = run_selftest(lambda t: self.test.update(stage=t))
            if old and old["fingerprint"] == p["fingerprint"]:
                p["calibration"] = old.get("calibration", {})
                save_profile(p)
            self.profile, self.stale = p, False
            self.test = dict(running=False, stage="", error=None)
        except Exception as e:
            self.test = dict(running=False, stage="", error=str(e))

    def _finished(self, folder):
        """Learn from how long the run really took."""
        a, m, p = _read(folder / "app.json", {}), _read(folder / "manifest.json", {}), self.profile
        if a.get("kind") == "run" and m.get("status") == "completed" and not a.get("resumed") and p:
            planner.calibrate(p, a["device"], planner.EXPERIMENTS[a["experiment"]]["kind"], a["predicted"], m["wall_seconds"])
            save_profile(p)

    def live(self):
        now = live()
        for r in (self.profile or {}).get("devices", {}).values():
            if r["device"] == "cuda" and r.get("ok"):
                used = _gpu_used()
                if used is not None:
                    now["gpu_free"] = max(0, r["memory_total"] - used)
        return now

    # ---- requests
    def get(self, path, q):
        p = self.profile
        if path == "/api/state":
            run = self.jobs.running()
            return dict(version=__version__, test=self.test, tested=bool(p), stale=self.stale, live=self.live(),
                        job=self.jobs.summary(self.jobs.folder(run)) if run else None)
        if path == "/api/machine":
            if not p:
                return dict(profile=None, features=[], training=None)
            now = self.live()
            return dict(profile={k: p[k] for k in ("hardware", "devices", "torch", "tested", "took", "busy")},
                        features=planner.features(p, now), training=planner.training(p, now) if p["devices"]["cpu"]["ok"] else None)
        if path == "/api/experiments":
            return dict(experiments=[dict(id=k, neural=k == "density_current", **{x: e[x] for x in ("title", "about", "dims", "params")})
                                     for k, e in planner.EXPERIMENTS.items()], budgets=[dict(id=a, title=b, seconds=c) for a, b, c in planner.BUDGETS])
        if path == "/api/plan":
            self._need_profile()
            return planner.plan(p, self.live(), _choice(q.get("experiment")), q.get("neural") == "1")
        if path == "/api/runs":
            return dict(runs=self.jobs.list())
        parts = path.split("/")
        if len(parts) >= 4 and parts[2] == "runs":
            rid, what = parts[3], parts[4] if len(parts) > 4 else ""
            if what == "":
                return self.jobs.summary(self.jobs.folder(rid))
            if what == "series":
                return self.jobs.series(rid)
            if what == "frames":
                return self.jobs.frames(rid)
            if what == "frame" and len(parts) == 6:
                return self.jobs.frame(rid, int(parts[5]))
            if what == "log":
                f = self.jobs.folder(rid) / "log.txt"
                return dict(text=f.read_text(encoding="utf-8", errors="replace")[-20000:] if f.exists() else "")
        raise KeyError("not found")

    def post(self, path, body):
        if path == "/api/test":
            self.start_test()
            return {}
        if path == "/api/start":
            self._need_profile()
            if self.test["running"]:
                raise RuntimeError("Wait for the computer test to finish.")
            name, neural = _choice(body.get("experiment")), bool(body.get("neural"))
            dx = body.get("spacing")
            e = planner.estimate(self.profile, self.live(), name, dx, neural)      # memory is checked again at the last moment
            if not e["ok"]:
                raise RuntimeError(e["reason"])
            params = body.get("params") or {}
            cfg = planner.build_config(name, dx, params, neural, e["device"], e["threads"] if e["device"] == "cpu" else 0)
            return dict(id=self.jobs.start_run(cfg, name, dx, params, neural, e["seconds"]))
        if path == "/api/train":
            self._need_profile()
            t = planner.training(self.profile, self.live())
            if not t["mode"]:
                raise RuntimeError(t["why"])
            seed = int(body.get("seed", 0))
            if not 0 <= seed <= 9999:
                raise ValueError("The seed must lie between 0 and 9999.")
            return dict(id=self.jobs.start_training(t["mode"], seed, t["seconds"]))
        if path == "/api/website":                                   # the browser model, with files by path; starts once
            if not getattr(self, "site", None):
                from ..website import Site, serve as serve_site
                self.site = Site()
                self.site_server = serve_site(self.site)
            return dict(url=f"http://127.0.0.1:{self.site_server.server_address[1]}/open?key={self.site.key}")
        if path == "/api/quit":
            if getattr(self, "site", None):
                self.site.close()
            self.closing.set()
            return {}
        parts = path.split("/")
        if len(parts) == 5 and parts[2] == "runs":
            rid, act = parts[3], parts[4]
            if act == "stop":
                self.jobs.stop(rid)
            elif act == "resume":
                self.jobs.resume(rid)
            elif act == "delete":
                self.jobs.delete(rid)
            elif act == "open":
                _open_folder(self.jobs.folder(rid))
            else:
                raise KeyError("not found")
            return {}
        raise KeyError("not found")

    def _need_profile(self):
        if not self.profile or not self.profile["devices"].get("cpu", {}).get("ok"):
            raise RuntimeError("Test this computer first.")


def _choice(name):
    if name not in planner.EXPERIMENTS:
        raise ValueError("unknown experiment")
    return name


_gpu_cache = [0.0, None]


def _gpu_used():
    if time.time() - _gpu_cache[0] > 5:
        from .probe import _out
        try:
            v = int(_out(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], 4).splitlines()[0]) * 2 ** 20
        except (IndexError, ValueError):
            v = None
        _gpu_cache[:] = [time.time(), v]
    return _gpu_cache[1]


def _open_folder(d):
    if sys.platform == "win32":
        os.startfile(d)                                  # noqa: S606 - a folder this app made
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(d)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def handler(app: App, port_of):
    static = resources.files("neuralwrf.app") / "static"
    pages = {f.name: f.read_bytes() for f in static.iterdir() if f.is_file()}
    headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "X-Frame-Options": "DENY",
               "Content-Security-Policy": "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'"}

    class H(BaseHTTPRequestHandler):
        server_version, protocol_version = "NeuralWRF", "HTTP/1.1"

        def log_message(self, *a):
            pass

        def send(self, code, body: bytes, kind="application/json", extra=()):
            self.send_response(code)
            for k, v in (*headers.items(), ("Content-Type", kind), ("Content-Length", str(len(body))), *extra):
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def reply(self, code, obj):
            self.send(code, json.dumps(obj).encode())

        def allowed(self):
            port = port_of()
            if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
                return False
            try:
                c = cookies.SimpleCookie(self.headers.get("Cookie", "")).get("nw")
            except cookies.CookieError:
                return False
            return c is not None and hmac.compare_digest(c.value.encode(), app.key.encode())

        def do_GET(self):
            u = urlsplit(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path == "/open" and hmac.compare_digest(q.get("key", "").encode(), app.key.encode()):
                return self.send(303, b"", "text/plain", (("Location", "/"), ("Set-Cookie", f"nw={app.key}; HttpOnly; SameSite=Strict; Path=/")))
            if not self.allowed():
                return self.send(403, b"Open NeuralWRF from its icon.", "text/plain")
            if not u.path.startswith("/api/"):
                name = "index.html" if u.path == "/" else u.path[1:]
                if name not in pages:
                    return self.send(404, b"Not found", "text/plain")
                return self.send(200, pages[name], {"woff2": "font/woff2"}.get(name.rsplit(".", 1)[-1]) or mimetypes.guess_type(name)[0] or "text/plain")
            self.answer(lambda: app.get(u.path, q))

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            if not self.allowed() or self.headers.get("Content-Type") != "application/json" or n > 65536:
                self.close_connection = True
                return self.send(403, b"{}")
            raw = self.rfile.read(n)
            self.answer(lambda: app.post(urlsplit(self.path).path, json.loads(raw or b"{}")))

        def answer(self, fn):
            app.last_seen = time.time()
            try:
                self.reply(200, fn())
            except (KeyError, FileNotFoundError):
                self.reply(404, dict(error="This run no longer exists."))
            except (ValueError, TypeError, RuntimeError) as e:
                self.reply(400, dict(error=str(e)))
            except (BrokenPipeError, ConnectionError):
                pass
            except Exception as e:
                self.reply(500, dict(error=f"{type(e).__name__}: {e}"))
    return H


def serve(app: App, port=0) -> ThreadingHTTPServer:
    s = ThreadingHTTPServer(("127.0.0.1", port), handler(app, lambda: s.server_address[1]))
    s.daemon_threads = True
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s
