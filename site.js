// The page: recorded storm at the top, the check, the choices, the run. All model work happens in engine/worker.js.
import { EXPERIMENTS, METRIC, METRICS, NEURAL, TECH, coarsest, cases, configure, defaults, plan, seconds, shapley, size, spacing, span, techDefaults, techUses } from "./plan.js";
import { GpuEngine } from "./engine/gpu.js";
import { place } from "./engine/reader.js";
import { PLACES, WorldMap, fetchWeather, ingredients, interp, isLand, loadLand, namelists, parseSounding, plainWords, table, tropics, typicalStorm } from "./world.js";
import { View3D } from "./view3d.js";
import { line, makeMaps, netcdf, restartFile } from "./maps.js";

const $ = id => document.getElementById(id), show = (id, on = true) => $(id).hidden = !on;
const framed = (() => { try { return window.top !== window; } catch { return true; } })(), still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const store = { get: k => { try { return JSON.parse(localStorage.getItem("neuralwrf." + k)); } catch { return null; } }, set: (k, v) => { try { v === null ? localStorage.removeItem("neuralwrf." + k) : localStorage.setItem("neuralwrf." + k, JSON.stringify(v)); } catch { } } };
const phone = /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent) || navigator.maxTouchPoints > 1 && Math.min(screen.width, screen.height) < 820;
const ENGINE = 3;                                        // raise this to make every visitor's computer be checked again
const el = (t, c, s) => { const e = document.createElement(t); if (c) e.className = c; if (s !== undefined) e.textContent = s; return e; };
let toastTimer; const toast = s => { $("toast").textContent = s; $("toast").classList.add("show"); clearTimeout(toastTimer); toastTimer = setTimeout(() => $("toast").classList.remove("show"), 6000); };
const clock = s => { s = Math.round(s); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };
const took = s => s < 90 ? `${Math.max(1, Math.round(s))} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`;

/* ---------- links that depend on where the page is hosted ---------- */
(() => {
  const own = document.querySelector("meta[name=repository]").content, m = location.hostname.match(/^([\w-]+)\.github\.io$/), first = location.pathname.split("/")[1];
  const repo = own || (m && `${m[1]}/${first && !first.includes(".") ? first : m[0]}`);
  if (!repo || own === "none") return;
  document.querySelectorAll("[data-repo-only]").forEach(e => e.hidden = false);
  document.querySelectorAll("[data-repo]").forEach(e => e.href = `https://github.com/${repo}${e.dataset.repo}`);
})();

/* ---------- the recorded storm ---------- */
let heroQuiet = false;                                   // true while a check or run needs the computer
(async () => {
  let view; try { view = new View3D($("heroView"), { drag: false }); } catch { return; }
  const m = await (await fetch("storm.json")).json(), b = new Uint8Array(await new Response((await fetch("storm.bin")).body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
  const { nx, ny, nz } = m, L = nx * ny, N = L * nz, S = 3 * N + L;
  view.set(m.minutes.map((_, f) => { const s = b.subarray(f * S, (f + 1) * S), data = new Uint8Array(4 * N); for (let i = 0; i < N; i++) { data[4 * i] = s[i]; data[4 * i + 1] = s[N + i]; data[4 * i + 2] = s[2 * N + i]; } return { volume: { nx, ny, nz, data }, rain: { nx, ny, bytes: s.slice(3 * N) }, km: m.km }; }));
  const last = m.minutes.length - 1, note = $("heroNote").firstElementChild, step = m.minutes[1] - m.minutes[0], at = p => { view.show(p); note.textContent = `Recorded run, ${m.grid_m / 1000} km grid, minute ${Math.round(m.minutes[0] + p * step)}`; };
  show("heroNote"); let playing = !still, seen = true, t = still ? last : 3, prev = 0, wait = 0, cost = 0;
  const label = () => $("heroPause").textContent = playing ? "Pause" : "Play"; label();
  $("heroPause").onclick = () => { playing = !playing; if (playing && t >= last) t = 0; label(); };
  new IntersectionObserver(e => seen = e[0].isIntersecting).observe($("heroView"));
  view.dist = 62; const place = () => { view.shift = innerWidth > 860 ? [.34, -.24] : [0, -.42]; view.draw(); }; place(); addEventListener("resize", place);
  at(t); view.scale = innerWidth > 1500 ? .8 : 1;
  requestAnimationFrame(function tick(now) {
    requestAnimationFrame(tick);
    const dt = Math.min(.1, (now - prev) / 1000); if (now - prev < 30) return; prev = now;
    if (!playing || !seen || heroQuiet || document.hidden) return;
    if (t >= last) { wait += dt; if (wait > 3) { wait = 0; t = 0; } return; }
    t = Math.min(last, t + dt * 1.6); view.az = -2.45 + .22 * Math.sin(t / last * Math.PI); at(t);
    cost = .9 * cost + .1 * dt; if (cost > .06 && view.scale > .35) { view.scale *= .85; cost = 0; }   // slow graphics: fewer pixels
  });
})().catch(() => { });

/* ---------- choices, and links that carry them ---------- */
const names = Object.keys(EXPERIMENTS), today = new Date(Date.now() - 864e5).toISOString().slice(0, 10), full = () => EXPERIMENTS[pick.name].kind === "full";
const newPlace = h => h ? { lat: 15, lon: 88, land: false, day: today, hour: 6, rows: null } : { lat: 22.57, lon: 88.36, land: true, day: today, hour: 9, rows: null };
const pick = { name: "supercell", dx: null, neural: false, params: Object.fromEntries(names.map(n => [n, defaults(n)])), tech: {}, where: { place: newPlace(false), hurricane: newPlace(true), data: { ...newPlace(true), first: 0, info: null, files: null } } };
const where = () => pick.where[pick.name], tech = () => full() ? pick.tech[pick.name] ||= techDefaults(pick.name, where()?.land ?? true) : undefined;
const TKEYS = Object.values(TECH).flatMap(g => Object.keys(g)), sgn = v => (v < 0 ? "m" : "p") + Math.round(Math.abs(v) * 100);
const toHash = () => { const e = EXPERIMENTS[pick.name], w = where(), t = tech(), d = t && techDefaults(pick.name, w?.land ?? true); return `#${pick.name}-${pick.dx}${Object.entries(e.params).map(([k, x]) => `-${x.key}${pick.params[pick.name][k] < 0 ? "m" : ""}${Math.round(Math.abs(pick.params[pick.name][k]) * 10)}`).join("")}${pick.neural ? "-l1" : ""}${w ? `-y${sgn(w.lat)}-x${sgn(w.lon)}-j${w.day.replaceAll("-", "")}-h${w.hour}` : ""}${t ? TKEYS.map((k, i) => t[k] !== d[k] ? `-z${i}e${Math.round(t[k] * 1000)}` : "").join("") : ""}`; };
function fromHash(h) {
  const [name, dx, ...rest] = h.slice(1).split("-"), e = Object.hasOwn(EXPERIMENTS, name) && EXPERIMENTS[name]; if (!e || !e.spacings.includes(+dx) && !(e.kind === "full" && +dx >= 50 && +dx <= 1e5)) return false;
  const get = k => rest.find(x => x[0] === k)?.slice(1);
  pick.name = name; pick.dx = +dx; pick.neural = name === "outflow" && NEURAL.includes(+dx) && rest.includes("l1");
  for (const [k, d] of Object.entries(e.params)) { const x = get(d.key), v = x === undefined ? NaN : (x[0] === "m" ? -x.slice(1) : +x) / 10; if (Number.isFinite(v)) pick.params[name][k] = Math.min(d.max, Math.max(d.min, d.step * Math.round(v / d.step))); }
  const w = pick.where[name], deg = x => /^[mp]\d+$/.test(x || "") ? (x[0] === "m" ? -1 : 1) * x.slice(1) / 100 : NaN;
  if (w) { const la = deg(get("y")), lo = deg(get("x")), j = get("j"), hr = +get("h"); if (Math.abs(la) <= 60 && Math.abs(lo) <= 180) { w.lat = la; w.lon = lo; w.moved = true; } if (/^20\d{6}$/.test(j || "")) { const day = `${j.slice(0, 4)}-${j.slice(4, 6)}-${j.slice(6)}`; if (!isNaN(new Date(day))) w.day = day; } if (Number.isInteger(hr) && hr >= 0 && hr < 24) w.hour = hr; }
  if (e.kind === "full") for (const x of rest) { const m = x.match(/^z(\d+)e(\d+)$/), k = m && TKEYS[m[1]], d = k && Object.values(TECH).find(g => g[k])[k]; if (d) { const v = m[2] / 1000; tech()[k] = d.flag ? +!!v : Math.min(d.max, Math.max(d.min, v)); } }
  return true;
}
let asked = fromHash(location.hash);
if (asked) requestAnimationFrame(() => $("run").scrollIntoView());

/* ---------- the check ---------- */
let worker, profile = null, watchdog, busy = null;
const spawn = on => { worker?.terminate(); worker = new Worker(new URL("engine/worker.js", import.meta.url), { type: "module" }); worker.onmessage = e => on(e.data); worker.onerror = e => { e.preventDefault(); on({ type: "failed", message: e.message || "The model could not be loaded." }); }; return worker; };
const STAGES = ["Loading", "Checking the processor", "Timing the processor", "Checking ice", "Looking", "Checking the graphics card's", "Timing the graphics", "Checking the graphics card on"];

function check(skipGpu = false) {
  if (busy) return;
  busy = "check"; heroQuiet = true; show("stageCheck"); show("stageReady", false); show("checkBar"); $("check").disabled = true;
  const fill = $("checkBar").firstElementChild; fill.style.width = "4%";
  const stop = () => { clearTimeout(watchdog); busy = null; heroQuiet = false; $("check").disabled = false; show("checkBar", false); };
  spawn(m => {
    clearTimeout(watchdog);
    if (m.type === "stage") {
      $("checkSay").textContent = `${m.text}\u2026`; fill.style.width = `${8 + 90 * Math.max(0, STAGES.findIndex(s => m.text.startsWith(s))) / STAGES.length}%`;
      watchdog = m.gpu ? setTimeout(() => { stop(); check(true); }, 60000) : setTimeout(() => { stop(); worker?.terminate(); $("checkSay").textContent = "The check got no answer for two minutes. Check your connection, reload the page and try again."; }, 120000);
    } else if (m.type === "checked") { stop(); worker.terminate(); worker = null; profile = { ...m.profile, engine: ENGINE, agent: navigator.userAgent, when: Date.now() }; store.set("profile", profile); $("checkSay").textContent = ""; ready(true); }
    else if (m.type === "failed") { stop(); $("checkSay").textContent = /could not be loaded|fetch/i.test(m.message) ? "Part of the model could not be downloaded. Check your connection and try again." : typeof WebAssembly === "undefined" || /wasm|WebAssembly|compile|SIMD/i.test(m.message) ? "This browser cannot run the model. Try a current Chrome, Edge, Firefox or Safari." : `The check could not finish: ${m.message} Try again, or use another browser.`; $("check").textContent = "Check again"; }
  }).postMessage({ cmd: "check", skipGpu });
}
$("check").onclick = () => check();
$("heroGo").onclick = () => { if (!profile && !busy) check(); };

/* ---------- what the check allows ---------- */
const hints = () => ({ phone, memory: navigator.deviceMemory, calibration: store.get("calibration") });
const plans = () => plan(profile, pick.name, pick.neural, hints(), tech(), where());
function ready(focus) {
  show("stageCheck", false); show("stageReady");
  setMode(store.get("mode") === "technical");
  const p = plan(profile, "supercell", false, hints()), fit = p.grids.filter(g => g.ok), best = p.grids.find(g => g.spacing === p.choice);
  $("verdict").textContent = !best ? "This device cannot run a storm here" : fit.at(-1).spacing === best.spacing ? `Your ${phone ? "phone" : "computer"} can grow a storm on a ${spacing(best.spacing)} grid in ${span(best.seconds)}` : `Your ${phone ? "phone" : "computer"} can grow a storm in ${span(best.seconds)}, or a finer one if you wait`;
  const box = $("devices"); box.replaceChildren();
  const cpu = el("p"); cpu.append(el("b", "", "Processor: "), profile.cpu.ok ? "gives the right answers." + (profile.cpu.full?.ok ? "" : " The newer parts (hurricane, lightning, chemistry, places) do not pass, so they are switched off.") : "its answers do not match the reference, so it is not used."); box.append(cpu);
  const g = profile.gpu, gpu = el("p"); gpu.append(el("b", "", "Graphics card: "), g.ok ? `gives the right answers${g.label ? ` (${g.label})` : ""}${g.software ? ", but the browser is imitating it in software, so it is slow" : ""}.${g.full?.ok ? " It can run everything except lightning." : " It is used for the splitting thunderstorm only."}` : g.reason); box.append(gpu);
  const again = el("p"), b = el("button", "", "Check again"); b.onclick = () => check(); again.append(`Checked ${Date.now() - profile.when < 6e5 ? "just now" : new Date(profile.when).toLocaleDateString(undefined, { day: "numeric", month: "long" })}. The result stays in this browser. `, b); box.append(again);
  choose();
  if (local) { show("pathBox"); if (!ready.done) { ready.done = true; fromProgram().catch(e => { $("fileSay").textContent = e.message; }); } }
  if (focus) { $("verdict").tabIndex = -1; $("verdict").focus({ preventScroll: true }); }
}
function choose() {
  const e = EXPERIMENTS[pick.name], box = $("experiments"); box.replaceChildren();
  for (const [k, x] of Object.entries(EXPERIMENTS)) { const l = el("label"), r = el("input"); r.type = "radio"; r.name = "experiment"; r.checked = k === pick.name; r.onchange = () => { pick.name = k; pick.dx = null; pick.neural = false; choose(); box.querySelector(":checked").focus(); }; const b = el("b", "", x.title); l.append(r, b, el("span", "", x.about), el("small", "", x.like === "WRF" ? "The storm core of WRF" : x.like.startsWith("with") ? "Can use a neural network" : k === "data" ? "Real cases, in the manner of WRF, HWRF and WRF-Chem" : `In the manner of ${x.like}`)); box.append(l); }
  const ps = $("params"); ps.replaceChildren();
  for (const [k, d] of Object.entries(e.params)) { const w = el("div", "param"), l = el("label"), o = el("output"), r = el("input"), set = () => { o.textContent = `${+(+r.value).toFixed(1)} ${d.unit}`; r.setAttribute("aria-valuetext", o.textContent); }; r.type = "range"; r.id = `p-${k}`; l.htmlFor = r.id; Object.assign(r, { min: d.min, max: d.max, step: d.step, value: pick.params[pick.name][k] }); r.oninput = () => { pick.params[pick.name][k] = +r.value; set(); }; set(); l.append(el("span", "", d.label), o); w.append(l, r); ps.append(w); }
  drawWhere(); drawTech();
  if (pick.name === "outflow") { const l = el("label", "tick"), c = el("input"), t = el("span"); c.type = "checkbox"; c.checked = pick.neural; c.onchange = () => { pick.neural = c.checked; if (!NEURAL.includes(pick.dx)) pick.dx = null; reach(); }; t.append(el("b", "", "Use the learned turbulence"), el("span", "soft", "A small neural network stands in for the swirls a coarse grid misses. Works on the 400 m and 200 m grids.")); l.append(c, t); ps.append(l); }
  reach();
}
function reach() {
  const p = plans(), box = $("reach"), top = Math.log(Math.max(600, ...p.grids.map(g => g.seconds || 0))), dev = { cpu: "processor", gpu: "graphics card" };
  if (!p.grids.some(g => g.ok && g.spacing === pick.dx)) { if (asked && pick.dx) toast(`The ${spacing(pick.dx)} grid in this link is too much for this ${phone ? "phone" : "computer"}, so a coarser one is chosen.`); pick.dx = p.choice; }
  asked = false; box.replaceChildren(); box.setAttribute("role", "radiogroup"); box.setAttribute("aria-label", "Grid");
  for (const g of p.grids) {
    const b = el("button", "rung"); b.setAttribute("role", "radio"); b.setAttribute("aria-checked", g.spacing === pick.dx); b.append(el("b", "", spacing(g.spacing)));
    if (g.ok) { const t = el("span"), i = el("i", g.device === "gpu" ? "gpu" : ""); i.style.width = `${Math.max(3, 100 * Math.log(Math.max(1.5, g.seconds)) / top)}%`; t.append(i); b.append(t, el("span", "", `${span(g.seconds)} on the ${dev[g.device]}`)); b.onclick = () => { pick.dx = g.spacing; reach(); box.querySelector("[aria-checked=true]")?.focus(); }; }
    else { b.setAttribute("aria-disabled", "true"); b.append(el("span", "", g.reason)); }
    box.append(b);
  }
  const g = p.grids.find(x => x.spacing === pick.dx), lacks = pick.name === "data" && !where().info; $("start").disabled = !g || !!busy || lacks;
  $("wrfBox").hidden = true;
  $("sum").textContent = lacks ? "Choose your files first." : !p.grids.length ? "This area is too small or too large for the grids on offer. Change its size, or set your own grid spacing." : g ? `${g.cfg.nx} \u00d7 ${g.cfg.ny} \u00d7 ${g.cfg.nz} = ${g.cells.toLocaleString("en")} grid cells, ${g.steps.toLocaleString("en")} time steps of ${+g.cfg.dt.toFixed(2)} s, ${size(g.bytes)} of memory` : "";
}
$("link").onclick = async () => { const u = location.href.split("#")[0] + toHash(); history.replaceState(null, "", toHash()); try { await navigator.clipboard.writeText(u); toast(pick.name === "data" ? "Link copied. It holds the settings, not your files." : "Link copied. Whoever opens it gets the same set-up, checked against their own computer."); } catch { toast("The address bar now holds the link to this set-up."); } };

/* ---------- the run ---------- */
let view, R = null, wake;
function begin() {
  const g = plans().grids.find(x => x.spacing === pick.dx), e = EXPERIMENTS[pick.name], p = { ...pick.params[pick.name] };
  if (!g?.ok || busy) return;
  if (where() && pick.name === "place") where().land = isLand(where().lat, where().lon);
  const { cfg, steps, every, rows, data } = configure(pick.name, pick.dx, p, pick.neural, tech(), where()); if (data && !where().files) return;
  history.replaceState(null, "", toHash());
  launch({ name: pick.name, cfg, steps, every, g, rows, data: data && { ...data, blobs: where().files, spec: { ...data.spec, land: shore(data.spec) } }, set: { p, tech: tech() && { ...tech() }, where: where() && { ...where() } }, standard: pick.name === "outflow" && p.cold === 15 && p.stability === 0,
    title: `${pick.name === "data" ? where().info.label : e.title}${where() && pick.name !== "hurricane" ? `: ${placeName(where())}` : ""}, ${spacing(pick.dx)} grid${pick.neural ? ", learned turbulence" : ""}` });
}
// land or sea on the model grid, from the coastlines, for files that do not say
function shore({ nx, ny, dx, lat0, lon0 }) { const q = Math.ceil(Math.max(nx, ny) / 96), w = Math.ceil(nx / q), h = Math.ceil(ny / q), c = Uint8Array.from({ length: w * h }, (_, a) => { const [la, lo] = place(lat0, lon0, ((a % w + .5) * q - nx / 2) * dx, ((Math.floor(a / w) + .5) * q - ny / 2) * dx); return isLand(la, ((lo + 540) % 360) - 180); }); return Uint8Array.from({ length: nx * ny }, (_, a) => c[Math.floor(Math.floor(a / nx) / q) * w + Math.floor(a % nx / q)]); }
const saves = on => { show("save", on && !framed); show("keep", on && !framed); };
function launch(run) {
  if (pool.length) stopAsk();
  const { cfg, steps } = run, box = run.data?.spec, big = Math.max(cfg.lx, cfg.ly) / 1e3, s = cfg.wide ? 110 / big : Math.min(1, 160 / big), high = Math.max(cfg.lz / 1e3 * s, cfg.kind === 2 ? 12 : 0), tall = 1.25 * high / (cfg.lz / 1e3 * s);
  R = { ...run, bolts: [], frames: [], pos: 0, follow: true, playing: false, state: "running", ranges: {}, done: run.resume?.steps || 0, from: run.resume?.steps || 0, km: [cfg.lx / 1e3 * s, cfg.ly / 1e3 * s, high], hours: steps * cfg.dt >= 12 * 3600, t0: box && run.set?.where?.info ? run.set.where.info.times[run.data.first] : run.t0 };
  busy = "run"; heroQuiet = true; if (profile) reach();
  show("stageRun"); $("runTitle").textContent = R.title; $("runSay").textContent = R.halved ? "The first try became unstable, so it starts again with half the time step." : "Starting\u2026"; $("runBar").firstElementChild.style.width = "0"; show("runBar"); show("why", false); $("answer").replaceChildren(); saves(false);
  $("tall").textContent = `Drag to turn. Heights are drawn ${tall < 1.3 ? "a quarter" : `about ${Math.round(tall)} times`} taller than true.`; show("player", false); show("threeD", false); $("chart").replaceChildren(); $("checks").replaceChildren(); $("pause").textContent = "Pause"; show("pause"); show("stop");
  R.paint = makeMaps($("panels"), R.name, cfg);
  if (cfg.kind) { show("threeD"); if (view === undefined) try { view = new View3D($("view")); } catch { view = null; } if (!view) show("threeD", false); else { view.clear(); view.set(R.frames); } }
  spawn(message).postMessage({ cmd: "start", cfg, device: R.g.device, steps, every: R.every, id: 1, data: R.data, resume: R.resume });
  $("runTitle").focus({ preventScroll: true }); $("stageRun").scrollIntoView();
  navigator.wakeLock?.request("screen").then(w => { if (busy === "run") wake = w; else w.release(); }).catch(() => { });
}
$("start").onclick = begin;
function rest() { busy = null; heroQuiet = false; wake?.release().catch(() => { }); wake = null; if (profile) reach(); }

function message(m) {
  if (!R) return;
  if (m.type === "frame") {
    for (const [k, p] of Object.entries(m.slices)) { const r = R.ranges[k] ||= ["ps", "o3_xz", "ground"].includes(k) ? [1e9, -1e9] : [0, 0]; for (const v of p.v) { if (v < r[0]) r[0] = v; if (v > r[1]) r[1] = v; } }
    R.frames.push({ time: m.time, slices: m.slices, stats: m.stats, volume: m.volume, rain: m.slices.rain, km: R.km });
    const n = R.frames.length; $("time").max = n - 1; show("player", n > 1);
    if (R.follow) seek(n - 1); else $("time").value = R.pos;
    chart();
  } else if (m.type === "note") { if (!R.halved) $("runSay").textContent = `${m.text}\u2026`; }
  else if (m.type === "progress" && R.state === "running") { R.spent = m.busy; R.done = m.done; status(); }
  else if (m.type === "paused" && R.state === "stopped") saves(true);
  else if (m.type === "done") {
    R.state = "done"; const c = store.get("calibration") || {}, key = `${R.g.device}/${R.name}`; if (m.busy > 5 && !R.halved && !R.resume) { c[key] = Math.min(5, Math.max(.2, (c[key] || 1) * m.busy / R.g.seconds)); store.set("calibration", c); }
    show("runBar", false); show("pause", false); show("stop", false); saves(true); rest();
    $("runSay").textContent = `Finished in ${took(m.busy)} on your ${R.g.device === "gpu" ? "graphics card" : "processor"}${R.halved ? `, with a time step of ${+R.cfg.dt.toFixed(2)} s because a longer one was unstable` : ""}. ${verdict()}`; checks(); why();
    if (R.frames.length > 1 && !still) { R.follow = false; R.pos = 0; play(true); }
  } else if (m.type === "state") { const b = m.restart ? restartFile(m, R.title, R.name) : netcdf(m, R.title), a = el("a"); a.href = URL.createObjectURL(b); a.download = `neuralwrf-${m.restart ? "saved" : R.name}-${Math.round(R.cfg.lx / R.cfg.nx)}m-${Math.round(m.time)}s.nc`; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 60000); $("save").disabled = $("keep").disabled = false; toast(m.restart ? `Saved ${a.download} (${size(b.size)}). To go on, open it under "Your own weather files"${R.data ? ", together with the files this run started from" : ""}.` : `Saved ${a.download} (${size(b.size)}). It holds the state at ${clock(m.time)}.`); }
  else if (m.type === "failed" && m.message === "unstable" && (R.halved || 0) < 2) { worker?.terminate(); worker = null; busy = null; const { cfg, steps, every, resume } = R; launch({ ...R, halved: (R.halved || 0) + 1, cfg: { ...cfg, dt: cfg.dt / 2 }, steps: steps * 2, every: every * 2, resume: resume && { ...resume, steps: resume.steps * 2 } }); }   // what a WRF user would do by hand
  else if (m.type === "failed") {
    R.state = "failed"; worker?.terminate(); worker = null; show("runBar", false); show("pause", false); show("stop", false); saves(false);
    const gpu = R.g.device === "gpu"; if (gpu && m.message !== "unstable" && profile) profile.gpu = { ok: false, reason: "It stopped during a run, so it is not used until you check again." };
    $("runSay").textContent = m.message === "unstable" ? "The model stayed unstable even with a quarter of the time step: the numbers grew without limit. Try a finer grid, more mixing or gentler settings." : m.message === "memory" ? "There was not enough free memory. Close other tabs, or choose a coarser grid." : gpu ? `The graphics card stopped responding. Press Start again to use the processor. (${m.message})` : `The run stopped: ${m.message}`;
    rest(); if (profile) ready();
  }
}
function status() { const left = R.spent > 1 ? R.spent * (R.steps - R.done) / (R.done - R.from) : null; $("runBar").firstElementChild.style.width = `${100 * (R.done - R.from) / (R.steps - R.from)}%`; $("runSay").textContent = `${R.state === "paused" ? "Paused at" : "Running on your " + (R.g.device === "gpu" ? "graphics card" : "processor") + ":"} ${R.hours ? "hour" : "minute"} ${Math.floor(R.done * R.cfg.dt / unit())} of ${Math.round(R.steps * R.cfg.dt / unit())}${R.state === "paused" ? "." : left === null ? "." : `, ${span(left)} left. Keep this tab open.`}`; }
$("pause").onclick = () => { const p = R.state === "running"; R.state = p ? "paused" : "running"; worker.postMessage({ cmd: p ? "pause" : "resume" }); $("pause").textContent = p ? "Continue" : "Pause"; if (R.done) status(); else $("runSay").textContent = p ? "Paused." : "Running."; };
$("stop").onclick = () => { const was = R.state; R.state = "stopped"; worker.postMessage({ cmd: "pause" }); show("runBar", false); show("pause", false); show("stop", false); if (was === "paused") saves(true); $("runSay").textContent = `Stopped at ${R.hours ? "hour" : "minute"} ${Math.floor((R.done || 0) * R.cfg.dt / unit())}. Everything up to then is below.`; rest(); checks(); why(); };
for (const k of ["save", "keep"]) $(k).onclick = () => { $("save").disabled = $("keep").disabled = true; worker.postMessage({ cmd: "state", restart: k === "keep" }); };
addEventListener("beforeunload", e => { if (busy === "run") e.preventDefault(); });

/* ---------- looking at the result ---------- */
function seek(p) { R.pos = p; $("time").value = p; const i = Math.round(p), f = R.frames[i]; if (view && f.volume) view.show(p); if (R.shown !== i || R.follow) { R.shown = i; R.paint(f.slices, R.ranges); } const a = R.frames[Math.floor(p)], b = R.frames[Math.min(R.frames.length - 1, Math.floor(p) + 1)], t = a.time + (p % 1) * (b.time - a.time); const w = R.t0 ? `${new Date(R.t0 + t * 1e3).toISOString().slice(0, 16).replace("T", " ")} UTC` : R.hours ? `Day ${Math.floor(t / 86400) + 1}, ${Math.floor(t % 86400 / 3600)} h` : `${clock(t)} min`; $("clock").textContent = w; $("time").setAttribute("aria-valuetext", w); }
function play(on) { R.playing = on; $("play").textContent = on ? "Pause" : "Play"; if (!on) return; R.follow = false; const me = R; let prev = performance.now(); requestAnimationFrame(function tick(now) { if (R !== me || !me.playing) return; const last = me.frames.length - 1, p = Math.min(last, me.pos + Math.min(.1, Math.max(0, now - prev) / 1000) * last / 8); prev = now; seek(p); if (p >= last) { play(false); me.follow = me.state === "running"; } else requestAnimationFrame(tick); }); }
$("play").onclick = () => { if (!R.playing && R.pos >= R.frames.length - 1) R.pos = 0; play(!R.playing); };
$("time").oninput = () => { play(false); const p = +$("time").value; R.follow = R.state === "running" && p >= R.frames.length - 1.01; seek(p); };
$("wind").onchange = () => { view.wind = $("wind").checked ? 1 : 0; view.draw(); };
const unit = () => R.hours ? 3600 : 60;
function chart() {
  if (R.frames.length < 2) return;
  const hur = R.cfg.wide, sea = R.name === "hurricane", x = R.frames.map(f => f.time / unit()), y = f => R.frames.map(a => f(a.stats)), xn = R.hours ? "hours" : "minutes"; let h = "";
  if (hur) h = `<h3>Strongest wind 10 m above the ${sea ? "sea" : "surface"}</h3>${line([{ n: "Wind", c: "#bd2f18", x, y: y(a => a.gust) }], xn, "m/s")}<h3>${sea ? "Pressure in the centre" : "Lowest pressure at the surface"}</h3>${line([{ n: "Lowest pressure", c: "#1d55b5", x, y: y(a => a.pmin), free: true }], xn, "hPa")}`;
  else h = `<h3>Strongest winds up and down</h3>${line([{ n: "Rising air", c: "#bd2f18", x, y: y(a => a.wmax) }, { n: "Sinking air", c: "#1d55b5", dash: "7 5", x, y: y(a => -a.wmin) }], xn, "m/s")}`;
  if (R.cfg.par?.ELEC) h += `<h3>Lightning</h3>${line([{ n: R.hours ? "Flashes per hour" : "Flashes per minute", c: "#7a3fa8", x: x.slice(1), y: R.frames.slice(1).map((f, i) => (f.stats.flashes - R.frames[i].stats.flashes) / (x[i + 1] - x[i])) }], xn, R.hours ? "per hour" : "per minute")}`;
  $("chart").innerHTML = h;
}
const peak = () => Math.max(...R.frames.map(f => f.stats.wmax));
// distance from the centre to where the air at the ground is 1 K colder
function front() { const p = R.frames.at(-1).slices.theta, dx = R.cfg.lx / p.nx; for (let i = p.nx - 2; i > p.nx / 2; i--) if (p.v[i] <= -1) return ((i + .5 + (-1 - p.v[i]) / (p.v[i + 1] - p.v[i])) * dx - R.cfg.lx / 2) / 1e3; return null; }
function verdict() { const w = peak(); if (R.name === "hurricane") { const v = R.frames.map(f => f.stats.gust), p = Math.min(...R.frames.map(f => f.stats.pmin)), m = Math.max(...v.slice(1)), cls = m < 17.5 ? "never became a named storm" : m < 33 ? "reached tropical-storm strength" : m < 43 ? "became a hurricane" : m < 50 ? "became a strong hurricane" : "became a major hurricane"; return `The swirl ${cls}: ${Math.round(m)} m/s at 10 m height and ${Math.round(p)} hPa in the centre. The sea cooled by up to ${(R.cfg.par.TS - 273.15 - Math.min(...R.frames.map(f => f.stats.tsfc[0]))).toFixed(1)} \u00b0C.`; }
  if (R.name === "data") { const s = R.frames.at(-1).stats; return `The strongest wind near the surface reached ${Math.round(Math.max(...R.frames.map(f => f.stats.gust)))} m/s, the lowest pressure ${Math.round(Math.min(...R.frames.map(f => f.stats.pmin)))} hPa, and up to ${Math.round(s.rainmax)} mm of rain fell.`; }
  if (R.name !== "outflow") { const s = R.frames.at(-1).stats; return w < 8 ? "No storm formed. The air was too dry or too stable, or the push too weak." : `The strongest updraft reached ${Math.round(w)} m/s, and up to ${Math.round(s.rainmax)} mm of rain fell.${s.flashes ? ` There were ${s.flashes.toLocaleString("en")} lightning flashes.` : ""}`; } const x = front(); return x ? `The gust front travelled ${x.toFixed(1)} km.` : ""; }
function checks() {
  const s = R.frames.at(-1).stats, c = Math.max(...R.frames.map(f => f.stats.courant)), li = [`Air gained or lost: ${Math.abs(s.massChange) < 1e-7 ? "less than 1 part in 10 million" : (Math.abs(s.massChange) * 1e6).toFixed(1) + " parts in a million"}.`];
  if (R.cfg.kind && !R.cfg.par?.RIM && !R.cfg.par?.SFC) li.push(`Water gained or lost, counting the rain on the ground: ${(Math.abs(s.waterChange) * 100).toPrecision(1)}%.`);
  li.push(`Largest Courant number: ${c.toFixed(2)}${c > 1.3 ? ". That is close to the limit of the method, so read the result with care" : ""}.`);
  if (R.standard && R.state === "done") { const x = front(); if (x) li.push(`Front position: ${x.toFixed(2)} km. The published 25 m reference is ${REF_FRONT} km.`); }
  if (R.cfg.par?.RIM) li[0] = "The edges are open, so air and water may enter and leave.";
  if (R.cfg.par?.ELEC) li.push(`Strongest electric field now: ${Math.round(s.field / 1000)} kV/m. Lightning starts at about ${Math.round(201.7 * R.cfg.par.BREAK)} kV/m near the ground and less higher up.`);
  const u = el("ul"); u.append(...li.map(t => el("li", "", t))); $("checks").replaceChildren(el("h3", "", "Checks on this run"), u);
}
const REF_FRONT = "15.53";

/* ---------- simple and technical ---------- */
function setMode(t) { document.body.classList.toggle("technical", t); document.querySelector(`input[name=mode][value=${t ? "technical" : "simple"}]`).checked = true; $("modeSay").textContent = t ? "Every switch and constant, soundings, and files for the real WRF." : "A few plain choices. Everything else is set for you."; store.set("mode", t ? "technical" : "simple"); skew(); }
document.querySelectorAll("input[name=mode]").forEach(i => i.onchange = () => { setMode(i.value === "technical"); drawTech(); });
function drawTech() {
  const box = $("tech"); box.replaceChildren(); const t = tech(); if (!t) { box.append(el("p", "soft", "This experiment has no further switches. The full-physics ones do: place, hurricane, lightning, smoke and ozone.")); return; }
  for (const [g, items] of Object.entries(TECH)) {
    const f = el("fieldset"), grid = el("div", "grid"); f.append(el("legend", "", g), grid);
    for (const [k, d] of Object.entries(items)) {
      if (!techUses[pick.name](k)) continue;
      if (d.flag) { const l = el("label", "tick"), c = el("input"); c.type = "checkbox"; c.id = "t-" + k; c.checked = !!t[k]; c.disabled = k === "elec" && !t.ice; c.onchange = () => { t[k] = +c.checked; if (k === "ice") { if (!c.checked) t.elec = 0; drawTech(); $("t-ice").focus(); } reach(); }; l.append(c, el("span", "", d.label)); grid.append(l); }
            else { const l = el("label", "field", d.label + (pick.name === "data" && ["K", "Ks", "zrat"].includes(k) ? " (0: automatic)" : "") + (d.unit ? `, ${d.unit}` : "")), c = el("input"); Object.assign(c, { type: "number", min: d.min, max: d.max, step: d.step, value: +(+t[k]).toFixed(3) }); c.onchange = () => { const v = +c.value; t[k] = Number.isFinite(v) && c.value !== "" ? Math.min(d.max, Math.max(d.min, v)) : t[k]; if (k === "nz") t[k] = Math.round(t[k]); if (k === "dx") { if (t.dx && t.dx < 50) t.dx = 50; pick.dx = t.dx || null; } c.value = t[k]; reach(); if (["width", "height", "hours"].includes(k)) drawWhere(); }; l.append(c); grid.append(l); }
    }
    if (grid.children.length) box.append(f);
  }
  const b = el("button", "", "Back to the usual values"); b.onclick = () => { delete pick.tech[pick.name]; drawTech(); reach(); drawWhere(); }; box.append(b);
}
$("wrf").onclick = () => {
  if (!pick.dx) return;
  const { cfg, steps } = configure(pick.name, pick.dx, pick.params[pick.name], pick.neural, tech(), where()), w = where() || { lat: 17.4, lon: 78.5, day: today, hour: 6 }, t = tech() || { nz: cfg.nz, ice: 0 };
  const n = namelists({ ...w, dx: cfg.lx / cfg.nx, nx: cfg.nx, ny: Math.max(cfg.ny, 10), hours: steps * cfg.dt / 3600, name: cfg.wide ? "hurricane" : pick.name, tech: { ...t, oml: pick.params[pick.name].mixed ?? 50 }, title: `${EXPERIMENTS[pick.name].title}, ${w.lat.toFixed(2)}, ${w.lon.toFixed(2)}, ${w.day}` });
  $("wps").value = n.wps; $("ninput").value = n.input; show("wrfBox"); $("wps").focus();
};
for (const [b, t] of [["copyWps", "wps"], ["copyInput", "ninput"]]) $(b).onclick = async () => { try { await navigator.clipboard.writeText($(t).value); toast("Copied."); } catch { $(t).select(); toast("Press Ctrl+C or Cmd+C to copy the selected text."); } };

/* ---------- the place ---------- */
let map = null, landReady = false;
const placeName = w => { const k = PLACES.find(p => Math.abs(p[1] - w.lat) < .15 && Math.abs(p[2] - w.lon) < .15); return (k ? k[0] : `${Math.abs(w.lat).toFixed(1)}\u00b0${w.lat < 0 ? "S" : "N"} ${Math.abs(w.lon).toFixed(1)}\u00b0${w.lon < 0 ? "W" : "E"}`); };
function moveTo(lat, lon) { const w = where(); { const m = pick.name === "data" ? 80 : 60; w.lat = Math.max(-m, Math.min(m, +lat.toFixed(2))); }; w.lon = +lon.toFixed(2); w.rows = null; w.source = ""; w.sst = undefined; const l = isLand(w.lat, w.lon); if (l !== w.land && pick.tech[pick.name]) pick.tech[pick.name].sun = l ? 1 : 0; w.land = l; $("airSay").textContent = ""; drawWhere(); reach(); }
function drawWhere() {
  const w = where(); show("where", !!w); if (!w) return;
  map ||= new WorldMap($("world"), moveTo);
  if (!landReady) { landReady = true; loadLand().then(() => { for (const v of Object.values(pick.where)) v.land = isLand(v.lat, v.lon); map.zoom(.3, w.lat, w.lon); drawWhere(); }).catch(() => { landReady = false; }); }
  const h = pick.name === "hurricane", own = pick.name === "data", t = tech(); map.set(w, t.width, t.height || t.width, own ? w.info?.box : null); $("lat").max = own ? 80 : 60; $("lat").min = -$("lat").max; for (const k of ["dayField", "hourField"]) show(k, !own); show("fileBox", own); if (own) drawFiles();
  $("spot").textContent = `${placeName(w)}, ${w.land ? "land" : "sea"}`; for (const k of ["lat", "lon", "day", "hour"]) if (document.activeElement !== $(k)) $(k).value = w[k]; $("day").max = new Date(Date.now() + 6 * 864e5).toISOString().slice(0, 10);
  show("airBox", !h && !own); if (own) { $("skew").hidden = true; return; } if (h) { if (w.land) $("spot").textContent += ". A hurricane needs sea, so the model treats the whole area as sea"; $("skew").hidden = true; return; }
  show("typical", !!w.rows); const rows = w.rows || table(typicalStorm(15, 14), 1e5), g = ingredients(rows), box = $("mix"), dl = el("dl");
  for (const [a, b] of plainWords(g)) dl.append(el("dt", "", a), el("dd", "", b)); const tl = el("dl", "techOnly"), km = v => v === null ? "none" : `${(v / 1000).toFixed(1)} km`;
  for (const [a, b] of [["CAPE", `${Math.round(g.cape)} J/kg`], ["CIN", g.cin === null ? "none" : `${Math.round(g.cin)} J/kg`], ["Cloud base", km(g.lcl)], ["Free rise from", km(g.lfc)], ["Storm top", km(g.el)], ["Freezing level", km(g.zero)], ["Shear 0 to 6 km", `${g.shear.toFixed(0)} m/s`], ["Helicity 0 to 3 km", `${Math.round(g.srh)} m\u00b2/s\u00b2`], ["Water in the column", `${g.pw.toFixed(0)} mm`]]) tl.append(el("dt", "", a), el("dd", "", b));
  box.replaceChildren(el("p", "small", w.rows ? `Air: ${w.source}.` : "Air: a typical storm day, not this place. Press the button for the real air."), dl, tl); w.g = g; w.shown = rows; skew();
}
function skew() {                                          // temperature, dew point and the rising parcel, slanted as on a weather balloon chart
  const w = where(), c = $("skew"); c.hidden = !(w?.g && pick.name === "place" && document.body.classList.contains("technical")); if (c.hidden) return;
  const d = Math.min(devicePixelRatio || 1, 2), W = c.clientWidth, H = 330; if (!W) return; c.width = W * d; c.height = H * d; const x = c.getContext("2d"); x.scale(d, d); x.font = "12px Archivo, sans-serif"; x.lineWidth = 1;
  const Z = 16000, Y = z => H - 24 - (H - 34) * z / Z, X = (t, z) => 38 + (W - 48) * ((t - 273.15 + 40 + z / 200) / 100), td = r => { const e = r.q * r.p / (.622 + r.q), l = Math.log(Math.max(e, 1) / 611.2); return 273.15 + 243.5 * l / (17.67 - l); };
  x.strokeStyle = "rgba(19,33,31,.16)"; x.fillStyle = "#13211f"; for (let z = 0; z <= 15000; z += 5000) { x.beginPath(); x.moveTo(38, Y(z)); x.lineTo(W, Y(z)); x.stroke(); x.fillText(`${z / 1000} km`, 3, Y(z) + 4); } for (let t = -120; t <= 40; t += 20) { x.beginPath(); x.moveTo(X(t + 273.15, 0), Y(0)); x.lineTo(X(t + 273.15, Z), Y(Z)); x.stroke(); if (t >= -20) x.fillText(`${t}\u00b0C`, X(t + 273.15, 0) - 10, H - 8); }
  x.save(); x.beginPath(); x.rect(38, 0, W, Y(0)); x.clip(); const draw = (f, col, dash) => { x.strokeStyle = col; x.lineWidth = 2.2; x.setLineDash(dash); x.beginPath(); for (let z = 0; z <= Z; z += 200) { const v = f(z); if (v === null || v === undefined) break; z ? x.lineTo(X(v, z), Y(z)) : x.moveTo(X(v, z), Y(z)); } x.stroke(); };
  draw(z => interp(w.shown, z, r => r.T), "#bd2f18", []); draw(z => interp(w.shown, z, td), "#1d55b5", []); draw(z => w.g.trace[z / 100], "#13211f", [5, 4]); x.restore();
  x.fillStyle = "#bd2f18"; x.fillText("temperature", 60, 16); x.fillStyle = "#1d55b5"; x.fillText("dew point", 136, 16); x.fillStyle = "#13211f"; x.fillText("rising parcel (dashed)", 200, 16);
}
addEventListener("resize", skew);
for (const k of ["lat", "lon"]) $(k).onchange = () => { const a = +$("lat").value, b = +$("lon").value; if (Number.isFinite(a) && Number.isFinite(b)) { moveTo(a, Math.max(-180, Math.min(180, b))); map?.zoom(1, where().lat, where().lon); } };
$("day").onchange = () => { if ($("day").value) { const w = where(); w.day = $("day").value; w.rows = null; drawWhere(); reach(); } }; $("hour").onchange = () => { const w = where(); w.hour = Math.min(23, Math.max(0, Math.round(+$("hour").value) || 0)); w.rows = null; drawWhere(); reach(); };
$("zoomIn").onclick = () => map?.zoom(.6, where().lat, where().lon); $("zoomOut").onclick = () => map?.zoom(1.7);
{ const k = $("known"); k.append(el("option", "", "Choose\u2026")); PLACES.forEach((p, i) => { const o = el("option", "", p[0]); o.value = i; k.append(o); }); k.onchange = () => { const p = PLACES[k.value]; if (p) { moveTo(p[1], p[2]); map?.zoom(1, p[1], p[2]); } }; }
$("getAir").onclick = async () => {
  const w = where(), key = `${w.lat} ${w.lon} ${w.day} ${w.hour}`, say = t => $("airSay").textContent = t; $("getAir").disabled = true; say("Asking for the air above this place\u2026");
  try { const a = await fetchWeather(w.lat, w.lon, w.day, w.hour); if (key !== `${w.lat} ${w.lon} ${w.day} ${w.hour}`) return; w.rows = a.rows; w.source = a.source; w.sst = a.sst; say(""); drawWhere(); reach(); }
  catch (e) { say(`The real air could not be fetched${/fetch|network|load failed|timed out|abort/i.test(e.message) ? framed ? ": this preview is not allowed to contact other sites. It works on the published website" : ". Check your connection" : `: ${e.message}`}. The typical storm day is used instead.`); }
  finally { $("getAir").disabled = false; }
};
$("typical").onclick = () => { where().rows = null; drawWhere(); reach(); };
$("usePaste").onclick = () => { try { const a = parseSounding($("paste").value); Object.assign(where(), { rows: a.rows, source: a.source }); $("airSay").textContent = ""; drawWhere(); reach(); toast("Sounding in use."); } catch (e) { $("airSay").textContent = e.message; } };

/* ---------- the visitor's own files ---------- */
const utc = t => new Date(t).toISOString().slice(0, 16).replace("T", " "), hoursLeft = w => (w.info.times.at(-1) - w.info.times[w.first]) / 36e5;
function drawFiles() {
  const w = where(), t = tech(); show("fileSet", !!w.info); show("goOn", !!w.kept); if (!w.info) return;
  const f = $("first"); if (f.dataset.n !== String(w.serial)) { f.dataset.n = w.serial; f.replaceChildren(...w.info.times.map((x, i) => { const o = el("option", "", utc(x)); o.value = i; return o; })); } f.value = w.first;
  for (const [k, v] of [["fHours", t.hours], ["fWidth", t.width], ["fHeight", t.height || t.width]]) if (document.activeElement !== $(k)) $(k).value = +v.toFixed(2);
}
function tellFiles() {
  const w = where(), i = w.info, n = i.times.length, gap = n > 1 ? (i.times[1] - i.times[0]) / 36e5 : 0, km = i.dx >= 1000 ? `${+(i.dx / 1000).toFixed(1)} km` : `${Math.round(i.dx)} m`;
  $("fileSay").textContent = `${i.label}: ${n === 1 ? `one time, ${utc(i.times[0])} UTC` : `${n} times, ${utc(i.times[0])} to ${utc(i.times.at(-1))} UTC, every ${+gap.toFixed(2)} h`}. ${i.nx} \u00d7 ${i.ny} points about ${km} apart, ${i.levels} levels. The dashed line on the map shows what the file covers.${n === 1 ? " With one time only, the air at the edges stays as it was at the start." : ""}${i.hill > 300 ? ` Mountains up to ${Math.round(i.hill).toLocaleString("en")} m are in this file, but the ground in this model is flat, so do not trust the result near them.` : ""}`;
}
let looking = null;
function openFiles(list) {
  const files = [...list]; if (!files.length || busy) return; looking?.terminate(); const w = looking = new Worker(new URL("engine/worker.js", import.meta.url), { type: "module" }), say = t => $("fileSay").textContent = t; say("Reading\u2026");
  const end = () => { w.terminate(); looking = null; $("files").value = ""; };
  w.onerror = e => { e.preventDefault(); end(); say("The files could not be opened."); };
  w.onmessage = ({ data: m }) => {
    end(); const o = pick.where.data; if (m.type === "failed") { say(`These files could not be used: ${m.message.replace(/\.$/, "")}.`); return; }
    o.kept = null;
    if (m.kind === "text") { try { const a = parseSounding(m.text); Object.assign(pick.where.place, { rows: a.rows, source: files[0].name, moved: true }); say(""); pick.name = "place"; pick.dx = null; choose(); toast("This is a single sounding, so it is now the air for \"Storm over a place\"."); } catch (e) { say(/\.gri?b2?$/i.test(files[0].name) ? "GRIB files must be converted to NetCDF first." : e.message); } }
    else if (m.kind === "restart") { const c = m.config; if (c.cfg.source && !m.rest.length) { say("This run started from your own files. Choose those files together with this one."); return; } say(""); o.kept = m; const h = m.time >= 12 * 3600; $("goOnSay").textContent = `A saved run: ${c.title}. It stopped at ${h ? `hour ${+(m.time / 3600).toFixed(1)}` : `minute ${+(m.time / 60).toFixed(1)}`}.`; $("moreUnit").textContent = h ? "hours" : "minutes"; $("more_").value = h ? 24 : 60; drawFiles(); }
    else {
      Object.assign(o, { files, info: m, first: 0, serial: (o.serial || 0) + 1, lat: +m.centre[0].toFixed(2), lon: +m.centre[1].toFixed(2) }); o.land = isLand(o.lat, o.lon); const t = tech(), b = m.box, W = Math.min(359, b.east - b.west) * 111.2 * Math.cos(Math.max(Math.abs(b.north), Math.abs(b.south)) * Math.PI / 180), H = (b.north - b.south) * 111.2, nice = x => { const q = x > 1000 ? 100 : x > 200 ? 20 : 4; return Math.max(16, Math.floor(x / q) * q); };
      t.width = nice(Math.min(3000, .92 * W)); t.height = nice(Math.min(3000, .92 * H)); t.hours = m.times.length > 1 ? Math.min(48, hoursLeft(o)) : 6; pick.dx = null; tellFiles(); drawTech(); applyWanted(); map?.zoom(Math.max(20, 2.2 * Math.max(b.east - b.west, 1.6 * (b.north - b.south))) / map.span(), o.lat, o.lon); drawWhere(); reach();
    }
  };
  w.postMessage({ cmd: "look", blobs: files });
}
$("files").onchange = () => openFiles($("files").files);
for (const [n, on] of [["dragover", 1], ["dragenter", 1], ["dragleave", 0], ["drop", 0]]) $("drop").addEventListener(n, e => { e.preventDefault(); $("drop").classList.toggle("over", !!on); if (n === "drop") openFiles(e.dataTransfer.files); });
$("example").onclick = async () => { try { const r = await fetch("example.nc"); if (!r.ok) throw 0; openFiles([new File([await r.blob()], "example.nc")]); toast("A made-up case: a weak cyclone over the Bay of Bengal, in the format of ERA5."); } catch { $("fileSay").textContent = "The example could not be downloaded."; } };
$("first").onchange = () => { const w = where(), t = tech(); w.first = +$("first").value; if (hoursLeft(w) > 0) t.hours = Math.min(t.hours, hoursLeft(w)); drawTech(); drawFiles(); reach(); };
for (const [id, k] of [["fHours", "hours"], ["fWidth", "width"], ["fHeight", "height"]]) $(id).onchange = () => { const t = tech(), d = TECH["Grid and time"][k], v = +$(id).value; if (v > 0) t[k] = Math.min(d.max, Math.max(k === "height" ? 16 : d.min, v)); $(id).value = +t[k].toFixed(2); drawTech(); drawWhere(); reach(); };
$("goOnGo").onclick = () => {
  const m = where().kept, c = m.config, v = +$("more_").value, more = Math.max(1, Math.round((v > 0 ? v : 1) * (m.time >= 12 * 3600 ? 3600 : 60) / c.cfg.dt)); if (busy) return;
  launch({ name: c.name, cfg: c.cfg, steps: c.steps + more, every: c.every, g: { device: c.cfg.kind === 2 && profile.gpu?.full?.ok && GpuEngine.can(c.cfg) && profile.gpu.speed.full?.at(-1)[1] > 2 * profile.cpu.speed.full[0][1] ? "gpu" : "cpu", seconds: 1 }, title: c.title, t0: c.t0, resume: m.saved, data: c.data && { ...c.data, blobs: m.rest, spec: { ...c.data.spec, land: shore(c.data.spec) } } });
};

/* ---------- served by the program on this computer: files by path, and settings from the command line ---------- */
const local = !!document.querySelector("meta[name=local]");
async function fetchFiles(list) { const out = []; for (const f of list) { $("fileSay").textContent = `Loading ${f.name} (${size(f.size)})\u2026`; const r = await fetch(f.url); if (!r.ok) throw new Error(`${f.name} could not be loaded`); out.push(new File([await r.blob()], f.name)); } openFiles(out); }
$("openPaths").onclick = async () => { $("openPaths").disabled = true; $("fileSay").textContent = "Reading\u2026"; try { const r = await fetch("open", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ paths: $("paths").value }) }), j = await r.json(); if (!r.ok) throw new Error(j.error); await fetchFiles(j.files); } catch (e) { $("fileSay").textContent = `${e.message.replace(/\.$/, "")}.`; } finally { $("openPaths").disabled = false; } };
let wanted = null;                                       // settings from the command line, used once the files are known
async function fromProgram() { const j = await (await fetch("local.json")).json(); wanted = j.settings; if (!j.files.length) return; pick.name = "data"; pick.dx = null; choose(); setMode(Object.keys(wanted).length > 0 || store.get("mode") === "technical"); drawTech(); await fetchFiles(j.files); }
function applyWanted() {
  if (!wanted || !where().info) return; const w = where(), t = tech(), q = wanted; wanted = null; const put = (k, v) => { if (v !== undefined) { const d = Object.values(TECH).find(g => g[k])[k]; t[k] = Math.min(d.max, Math.max(d.min, v)); } };
  if (q.lat !== undefined) w.lat = q.lat; if (q.lon !== undefined) w.lon = q.lon; if (q.width !== undefined) { put("width", q.width); t.height = 0; } put("height", q.height); put("dx", q.dx); put("dts", q.dt); put("hours", q.hours); put("nz", q.levels && Math.round(q.levels)); if (q.lightning) t.elec = 1; if (q.chemistry) t.chem = 1; if (t.dx) pick.dx = t.dx; drawTech(); drawWhere(); reach();
}

/* ---------- the download ---------- */
$("agree").onchange = () => { const a = $("getIt"), on = $("agree").checked; a.setAttribute("aria-disabled", !on); on ? a.href = "NeuralWRF.zip" : a.removeAttribute("href"); };
$("getIt").onclick = async e => {
  if (!$("agree").checked) { e.preventDefault(); $("getSay").textContent = "Tick the box first."; return; }
  e.preventDefault(); if (local) { $("getSay").textContent = "You are using the program already."; return; }
  try { const r = await fetch("NeuralWRF.zip", { method: "HEAD" }); if (!r.ok) throw 0; const a = el("a"); a.href = "NeuralWRF.zip"; a.download = "NeuralWRF.zip"; a.click(); $("getSay").textContent = "The download has started."; } catch { $("getSay").textContent = "The download is not on this copy of the page. It appears when the website is published from GitHub."; }
};

/* ---------- why ---------- */
const bar = (label, sub, v, lo, hi, text, color) => { const r = el("div", "hbar"), a = el("span", "", label), t = el("div"), i = el("i"), b = el("b", "", text), z = el("u"), P = x => 100 * (x - lo) / (hi - lo); if (sub) a.append(el("small", "", sub)); i.style.cssText = `left:${P(Math.min(0, v))}%;width:${Math.max(.3, Math.abs(P(v) - P(0)))}%;background:${color}`; z.style.left = `${P(0)}%`; const e = P(v); b.style.cssText = v < 0 ? e > 16 ? `right:${101 - e}%` : `left:${P(0) + 1}%` : e < 80 ? `left:${e + 1}%` : e - P(0) > 14 ? `right:${101 - e}%;color:#fff` : `right:${101 - P(0)}%`; t.append(i, z, b); r.append(a, t); return r; };
let pool = [];
function why() {
  const box = $("reasons"); box.replaceChildren(); show("why"); const s = R.frames.at(-1).stats, best = R.frames.reduce((a, f) => f.stats.wmax > a.stats.wmax ? f : a);
  if (R.cfg.kind && best.stats.lift && best.stats.wmax > 5) {
    const l = best.stats.lift, all = [l.warm, l.moist, l.load], lo = Math.min(0, ...all) * 1.35, hi = Math.max(0, ...all) * 1.35;
    box.append(el("p", "", `What pushed and what held back the strongest updraft (${Math.round(best.stats.wmax)} m/s, at ${R.name === "hurricane" ? `hour ${Math.round(best.time / 3600)}` : `minute ${Math.round(best.time / 60)}`}). The unit is energy per kilogram of air, summed over the rising column. Pressure in the storm supplies the rest.`), bar("Warmth", "air lighter because it is warmer", l.warm, lo, hi, `${Math.round(l.warm)} J/kg`, "#bd2f18"), bar("Vapour", "moist air is lighter than dry air", l.moist, lo, hi, `${Math.round(l.moist)} J/kg`, "#bd2f18"), bar("Weight of water and ice", "", l.load, lo, hi, `${Math.round(l.load)} J/kg`, "#1d55b5"));
  }
  if (s.heat && s.heat[0] > 0) {
    const n = [["Vapour turning to cloud", 0], ["Vapour turning to ice", 4], ["Water freezing", 2], ["Heat from the ground or sea", 6], ["Cloud and rain evaporating", 1], ["Ice evaporating", 5], ["Ice melting", 3], ["Heat loss to space", 8]].map(([a, i]) => [a, s.heat[i] / 1e15]).filter(x => Math.abs(x[1]) > .005 * s.heat[0] / 1e15), lo = Math.min(0, ...n.map(x => x[1])) * 1.35, hi = Math.max(...n.map(x => x[1])) * 1.35;
    box.append(el("p", "gap", "What warmed (red) and cooled (blue) the air, over the whole run, in petajoules."), ...n.map(([a, v]) => bar(a, "", v, lo, hi, v.toLocaleString("en", { maximumSignificantDigits: 3 }), v > 0 ? "#bd2f18" : "#1d55b5")));
    if (s.heat[7] > 0) box.append(el("p", "gap", `The ${R.cfg.par.SFC === 1 ? "sea" : "ground"} also gave moisture that can release ${(s.heat[7] / 1e15).toLocaleString("en", { maximumSignificantDigits: 3 })} petajoules when it turns to cloud.`));
  }
  if (!R.set) { show("ask", false); return; }
  let c = cases(R.name, R.set.p, R.set.tech, R.set.where); for (const x of c.runs) if (x.data) x.data = { ...x.data, blobs: R.data.blobs, spec: { ...x.data.spec, land: shore(x.data.spec) } };
  const cost = (d = "cpu") => c.runs.reduce((a, r) => a + seconds(profile, R.name, r.cfg, r.steps, false, hints(), d), 0), dx0 = spacing(R.set.tech ? coarsest(R.name, R.set.tech) : EXPERIMENTS[R.name].spacings[0]);
  let k = Math.max(1, Math.min(phone ? 3 : R.data ? 4 : 8, c.runs.length, (navigator.hardwareConcurrency || 2) - 1)), t = () => cost(R.askOn) / k; R.askOn = "cpu"; const kd = EXPERIMENTS[R.name].kind; if (profile.gpu?.ok && !profile.gpu.software && (kd === "storm" || kd === "full" && profile.gpu.full?.ok && profile.gpu.speed.full?.length) && c.runs.every(x => GpuEngine.can(x.cfg)) && cost("gpu") < cost() / k) { R.askOn = "gpu"; k = 1; } if (t() > 1200 && c.factors.length > 3) c = cases(R.name, R.set.p, R.set.tech, R.set.where, 3); R.cases = c; R.pool = k; R.dx0 = dx0;
  show("ask", c.factors.length > 0); show("askGo"); show("askStop", false); show("askBar", false);
  $("askSay").textContent = `To see what mattered most, the page can run ${c.runs.length} small versions of this on the ${dx0} grid, with each of these changed or not: ${c.factors.map(f => f.label.toLowerCase()).join(", ")}. It takes ${span(t())}.`;
}
function stopAsk() { pool.forEach(w => w.terminate()); pool = []; if (busy === "ask") busy = null; heroQuiet = false; show("askBar", false); show("askGo"); show("askStop", false); if (profile) reach(); }
$("askStop").onclick = stopAsk;
$("askGo").onclick = () => {
  if (busy) return; const { factors: f, runs } = R.cases, me = R, val = Array(runs.length), share = Array(runs.length).fill(0); let next = 0, done = 0; busy = "ask"; heroQuiet = true; reach(); show("askGo", false); show("askStop"); show("askBar"); $("askBar").firstElementChild.style.width = "0"; $("answer").replaceChildren();
  const give = w => { if (next < runs.length) { const i = next++; w.postMessage({ cmd: "single", id: i, cfg: runs[i].cfg, steps: runs[i].steps, every: runs[i].every, device: me.askOn, data: runs[i].data }); } };
  for (let i = 0; i < me.pool; i++) { const w = new Worker(new URL("engine/worker.js", import.meta.url), { type: "module" }); pool.push(w); w.onmessage = ({ data: m }) => { if (m.type === "part") { share[m.id] = m.share; $("askBar").firstElementChild.style.width = `${100 * share.reduce((a, b) => a + b, 0) / runs.length}%`; } else if (m.type === "answer") { val[m.id] = m.value; if (++done === runs.length) { stopAsk(); show("ask", false); answer(me, f, val); } else give(w); } else if (m.type === "failed") { stopAsk(); $("answer").replaceChildren(el("p", "note", m.message === "memory" ? "There was not enough free memory for these runs. Close other tabs and try again." : `One of the runs stopped: ${m.message}`)); } }; give(w); }
};
function answer(me, f, val) {
  const box = $("answer"), wants = { supercell: ["wmax", "rain"], outflow: ["gust"], lightning: ["flashes", "wmax", "rain"], air: ["wmax", "rain", "flashes"], place: ["wmax", "rain", "gust"], hurricane: ["wind", "pmin", "rain"], data: ["rain", "gust", "pmin", "wmax"] }[me.name]; let m = METRICS[me.name];
  const draw = () => {
    const [label, u] = METRIC[m], v = val.map(x => x[m]), phi = shapley(f.length, v), a = v[0], b = v.at(-1), fmt = x => Math.abs(x) >= 100 ? Math.round(x).toLocaleString("en") : x.toFixed(1), lo = Math.min(0, ...phi) * 1.4 || -.01, hi = Math.max(0, ...phi) * 1.4 || .01, top = phi.map((x, i) => [Math.abs(x), i]).sort((x, y) => y[0] - x[0])[0][1], pick_ = el("div", "row tight"), sel = el("select"), lab = el("label", "field", "Explain"); for (const w of wants) { const o = el("option", "", METRIC[w][0]); o.value = w; o.selected = w === m; sel.append(o); } sel.onchange = () => { m = sel.value; draw(); $("answer").querySelector("select").focus(); }; lab.append(sel); pick_.append(lab);
    const small = Math.abs(phi[top]) < 1e-6;
    box.replaceChildren(el("h3", "gap", small ? "None of these changed it" : `${f[top].label} mattered most`), pick_, el("p", "", `${label}: ${fmt(b)} ${u} in your version, ${fmt(a)} ${u} with all of these changed. The bars share out the difference and add up to it exactly.`), ...phi.map((x, i) => bar(f[i].label, `compared with ${f[i].other}`, x, lo, hi, `${x > 0 ? "+" : "\u2212"}${fmt(Math.abs(x))} ${u}`, x > 0 ? "#bd2f18" : "#1d55b5")), el("p", "soft small", `Each bar is the average effect of one change over every order in which the changes could be made (Shapley values), from ${val.length} runs on the ${me.dx0} grid${me.name === "hurricane" ? " over at most three days" : me.name === "data" ? " over at most 12 hours" : ""}. A finer grid can give other numbers.`));
    const d = el("details", "techOnly"), t = el("table"), w = el("div", "scroll"); d.append(el("summary", "", "All runs"), w); w.append(t); const h = el("tr"); h.append(...f.map(x => el("th", "", x.label)), el("th", "", `${label}${u ? `, ${u}` : ""}`)); t.append(h); val.forEach((x, i) => { const r = el("tr"); r.append(...f.map((y, q) => el("td", "", i >> q & 1 ? "yours" : y.other)), el("td", "", fmt(x[m]))); t.append(r); }); box.append(d);
  };
  draw();
}

/* ---------- start ---------- */
const kept = store.get("profile");
if (kept?.engine === ENGINE && kept.agent === navigator.userAgent && Date.now() - kept.when < 30 * 864e5) { profile = kept; ready(); }
if ("serviceWorker" in navigator && !local && !framed && isSecureContext) navigator.serviceWorker.register("sw.js").catch(() => { });
