// The home page: a recorded storm behind the title. Old links to a set-up lead on to the model page.
import { View3D } from "./view3d.js";

if (/^#(supercell|outflow|hurricane|place|lightning|air|data|run)\b/.test(location.hash)) location.replace("model.html" + (location.hash === "#run" ? "" : location.hash));
if (location.hash === "#more") location.replace("download.html");
const $ = id => document.getElementById(id), still = matchMedia("(prefers-reduced-motion: reduce)").matches;
(async () => {
  let view; try { view = new View3D($("heroView"), { drag: false }); } catch { return; }
  const m = await (await fetch("storm.json")).json(), b = new Uint8Array(await new Response((await fetch("storm.bin")).body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
  const { nx, ny, nz } = m, L = nx * ny, N = L * nz, S = 3 * N + L;
  view.set(m.minutes.map((_, f) => { const s = b.subarray(f * S, (f + 1) * S), data = new Uint8Array(4 * N); for (let i = 0; i < N; i++) { data[4 * i] = s[i]; data[4 * i + 1] = s[N + i]; data[4 * i + 2] = s[2 * N + i]; } return { volume: { nx, ny, nz, data }, rain: { nx, ny, bytes: s.slice(3 * N) }, km: m.km }; }));
  const last = m.minutes.length - 1, at = p => view.show(p);
  $("heroPause").hidden = false; let playing = !still, seen = true, t = Math.round(last * (still ? .8 : .35)), prev = 0, wait = 0, cost = 0;
  const label = () => $("heroPause").textContent = playing ? "Pause" : "Play"; label();
  $("heroPause").onclick = () => { playing = !playing; if (playing && t >= last) t = 0; label(); };
  new IntersectionObserver(e => seen = e[0].isIntersecting).observe($("heroView"));
  view.dist = 62; const place = () => { view.shift = innerWidth > 860 ? [.34, -.24] : [0, -.42]; view.draw(); }; place(); addEventListener("resize", place);
  at(t); view.scale = innerWidth > 1500 ? .8 : 1;
  requestAnimationFrame(function tick(now) {
    requestAnimationFrame(tick);
    const dt = Math.min(.1, (now - prev) / 1000); if (now - prev < 30) return; prev = now;
    if (!playing || !seen || document.hidden) return;
    if (t >= last) { wait += dt; if (wait > 3) { wait = 0; t = 0; } return; }
    t = Math.min(last, t + dt * 1.6); view.az = -2.45 + .22 * Math.sin(t / last * Math.PI); at(t);
    cost = .9 * cost + .1 * dt; if (cost > .06 && view.scale > .35) { view.scale *= .85; cost = 0; }   // slow graphics: fewer pixels
  });
})().catch(() => { });
if ("serviceWorker" in navigator && window.top === window && isSecureContext && !document.querySelector("meta[name=local]")) navigator.serviceWorker.register("sw.js").catch(() => { });
