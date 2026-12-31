// Background thread: checks the computer and runs the model, so that the page never freezes.
import { CpuEngine, MAPS, layout, loadCpu } from "./cpu.js";
import { GpuEngine, openGpu } from "./gpu.js";
import { compare, config, fullConfig, loadKey } from "./check.js";
import { NEEDED, diagnose, slices, volume } from "./volume.js";
import { air, describe } from "./reader.js";

const BASE = new URL(".", import.meta.url);
let gpu, engine, run = null, wait = null;
const post = (type, data = {}, move = []) => self.postMessage({ type, ...data }, move);
const pause = () => new Promise(r => setTimeout(r, 0));

const STORM = n => ({ kind: 1, nx: n, ny: n, nz: 40, lx: n * 2000, ly: n * 2000, lz: 20000, dt: 7.5, a: 3, b: 30, c: .014, K: 500, Ks: 1500, neural: 0, interval: 1 });
const SLICE = (n, neural) => ({ kind: 0, nx: n, ny: 1, nz: n / 8, lx: 51200, ly: 1000, lz: 6400, dt: 512 / n, a: -15, b: 0, c: 0, K: 75, Ks: 75, neural, interval: neural ? 4 : 1 });
const seed = cfg => new CpuEngine({ ...cfg, nx: 8, ny: 8 });

async function speed(make, seconds) {
  const e = await make();
  await e.step(4);
  let n = 0; const t = performance.now(), spent = () => (performance.now() - t) / 1000;
  while (n < 4 || spent() < seconds && n < 4000) { await e.step(4); n += 4; if (spent() > 4) break; }
  const s = spent(); e.free();
  return [e.cfg.nx * e.cfg.ny * e.cfg.nz, e.cfg.nx * e.cfg.ny * e.cfg.nz * n / s];
}

async function check({ skipGpu }) {
  const t0 = performance.now(), out = { cpu: null, gpu: null };
  post("stage", { text: "Loading the model" });
  await loadCpu(BASE);
  const key = await loadKey(BASE);
  post("stage", { text: "Checking the processor's answers" }); await pause();
  const a = await compare(new CpuEngine(config(key.storm.init)), "storm"), b = await compare(new CpuEngine(config(key.outflow.init)), "outflow");
  out.cpu = { ok: a.ok && b.ok, error: a.error, limit: a.limit };
  if (out.cpu.ok) {
    post("stage", { text: "Timing the processor" }); await pause();
    const storm = [await speed(() => new CpuEngine(STORM(32)), .5)];
    if (storm[0][1] > 3e5) storm.push(await speed(() => new CpuEngine(STORM(64)), .5));
    const slice = []; for (const n of [128, 512]) slice.push(await speed(() => new CpuEngine(SLICE(n, 0)), .3));
    out.cpu.speed = { storm, slice, neural: [await speed(() => new CpuEngine(SLICE(128, 1)), .3)] };
  }
  if (out.cpu.ok) {
    post("stage", { text: "Checking ice, lightning, sea and air chemistry" }); await pause();
    const f = await compare(new CpuEngine(fullConfig(key.full)), "full"), g = await compare(new CpuEngine(fullConfig(key.sea)), "sea"); out.cpu.full = { ok: f.ok && g.ok, error: Math.max(f.error, g.error), limit: f.limit }; await pause();
    if (f.ok) { const t = performance.now(); let n = 0; const e2 = new CpuEngine({ ...fullConfig(key.full), nx: 32, ny: 32 }); while (n < 12 || performance.now() - t < 700) { await e2.step(4); n += 4; } out.cpu.speed.full = [[32 * 32 * e2.cfg.nz, 32 * 32 * e2.cfg.nz * n / ((performance.now() - t) / 1000)]]; e2.free(); }
  }
  if (skipGpu) out.gpu = { ok: false, reason: "The graphics card stopped answering during the check, so it is not used." };
  else try {
    post("stage", { text: "Looking for a graphics card", gpu: true });
    gpu = await openGpu();
    if (!gpu) out.gpu = { ok: false, none: true, reason: navigator.gpu ? "This browser found no graphics card that it can use." : "This browser does not offer WebGPU. Current Chrome, Edge and Safari do." };
    else {
      post("stage", { text: "Checking the graphics card's answers", gpu: true });
      const cfg = config(key.storm.init), e = await GpuEngine.create(gpu, cfg, seed(cfg)), r = await compare(e, "storm"); e.free();
      out.gpu = { ...r, label: gpu.label, limitBytes: gpu.limit, software: gpu.software };
      if (!r.ok) out.gpu.reason = "Its answers do not match the reference, so it is not used.";
      else {
        const storm = [];
        for (const n of [32, 64, 128, 192]) {
          const c = STORM(n);
          if (GpuEngine.bufferBytes(c) > gpu.limit || storm.length && c.nx * c.ny * c.nz * 8 / storm.at(-1)[1] > 2.5) break;
          post("stage", { text: "Timing the graphics card", gpu: true });
          storm.push(await speed(() => GpuEngine.create(gpu, c, seed(c)), .5));
        }
        out.gpu.speed = { storm };
        post("stage", { text: "Checking the graphics card on ice, sea and ground", gpu: true });
        try {
          const ok = []; for (const n of ["sea", "land"]) { const c = fullConfig(key[n]), e = await GpuEngine.create(gpu, c, new CpuEngine(c)); ok.push(await compare(e, n)); e.free(); }
          out.gpu.full = { ok: ok.every(x => x.ok), error: Math.max(...ok.map(x => x.error)) };
          if (out.gpu.full.ok) { const full = [], c0 = fullConfig(key.sea); for (const n of [32, 64, 128]) { const c = { ...c0, nx: n, ny: n, lx: c0.lx * n / 16, ly: c0.ly * n / 16, nz: 40, prof: Object.fromEntries(Object.entries(c0.prof).map(([k, v]) => [k, Array.from({ length: 40 }, (_, i) => v[i >> 1])])) }; if (GpuEngine.bufferBytes(c) > gpu.limit || full.length && n * n * 40 * 8 / full.at(-1)[1] > 2.5) break; full.push(await speed(() => GpuEngine.create(gpu, c, new CpuEngine(c)), .5)); } out.gpu.speed.full = full; }
        } catch (e) { out.gpu.full = { ok: false, error: 1 }; }
      }
    }
  } catch (e) { out.gpu = { ok: false, reason: `The graphics card failed during the check, so it is not used. (${String(e.message).slice(0, 140)})` }; }
  out.took = (performance.now() - t0) / 1000;
  post("checked", { profile: out });
}

async function frame(r) {
  const f = await engine.read(NEEDED(r.cfg)), d = diagnose(r.cfg, f, engine.base, r.land), s = slices(r.cfg, f, engine.base, r.land), v = r.cfg.kind ? volume(r.cfg, f, engine.base) : null;
  r.first ??= d;
  d.waterChange = r.first.water ? d.water / r.first.water - 1 : 0; d.massChange = d.mass - r.first.mass;
  if (r.cfg.kind === 2) { d.heat = await engine.heat(); if (r.cfg.par.ELEC) { const fl = engine.flashes(r.seen || 0); r.seen = fl.count; d.flashes = fl.count; d.field = fl.field; r.bolts = fl.list; } }
  post("frame", { id: r.id, time: r.done * r.cfg.dt, slices: s, volume: v, stats: d, bolts: r.bolts }, [...Object.values(s).map(p => p.v.buffer), ...(v ? [v.data.buffer] : [])]);
  return d;
}

// one run without pictures, for the question "did it matter?"; answers with the extremes over the run
async function single({ cfg, steps, every, id, device: gpuFor, data }) {
  await loadCpu(BASE); files = null;
  const e = await open(cfg, gpuFor, data), o = { wmax: 0, gust: 0, wind: 0, rain: 0, pmin: 2000, flashes: 0 }, names = NEEDED(cfg).filter(n => !/^q\d/.test(n)), land = data ? e.cpu.land() : null;
  for (let n = 0; n < steps;) {
    if (n * cfg.dt >= e.turn - .5 * cfg.dt) e.turn = await nextEdges(e.cpu, e.card);
    const s = Math.min(every, steps - n, e.turn === Infinity ? steps : Math.max(1, Math.ceil(e.turn / cfg.dt - 1e-6) - n)); await e.engine.step(s); n += s; const d = diagnose(cfg, await e.engine.read(names), e.engine.base, land); if (!d.ok) throw new Error("unstable");
    o.wmax = Math.max(o.wmax, d.wmax); o.gust = Math.max(o.gust, d.gust); if (n > steps * .6) o.wind = Math.max(o.wind, d.gust); o.rain = d.rainmax; if (d.pmin) o.pmin = Math.min(o.pmin, d.pmin); post("part", { id, share: n / steps });
  }
  if (cfg.kind === 2 && cfg.par.ELEC) o.flashes = e.engine.flashes(0).count;
  e.engine.free(); post("answer", { id, value: o });
}

// the engine for a run: from a formula, from the visitor's files, or from a saved run
async function open(cfg, device, data, resume) {
  const a = data ? await begin(cfg, data.blobs, data.spec, data.first, data.last) : null, gpuRun = device === "gpu", cpu = cfg.kind === 2 || !gpuRun ? new CpuEngine(cfg, a) : null, t0 = resume ? resume.steps * cfg.dt : 0;
  if (resume) cpu.restore(resume.fields, resume.maps, resume.steps);
  let turn = Infinity; if (data) { turn = await nextEdges(cpu, null); while (turn <= t0 + .5 * cfg.dt && turn !== Infinity) turn = await nextEdges(cpu, null); }   // the time after the start when the edges need the next time of the files
  if (!gpuRun) return { engine: cpu, cpu, card: null, turn };
  gpu ||= await openGpu(); const card = await GpuEngine.create(gpu, cfg, cpu || seed(cfg)); card.steps = resume?.steps || 0; return { engine: card, cpu, card, turn };
}

// the visitor's files: the first time becomes the start, later times steer the edges
let files = null;
async function begin(cfg, blobs, spec, first, last) {
  post("note", { text: "Reading your files" });
  files = { d: await describe(blobs), spec, at: first, last }; const a = await air(files.d, spec, first), A = spec.nx * spec.ny, nz = spec.nz;
  if (a.outside > .05) throw new Error(`the file does not cover this area: ${Math.round(100 * a.outside)}% of it lies outside. Choose a smaller area or another centre.`);
  for (let q = 0; q < A; q++) if (!Number.isFinite(a.land[q])) a.land[q] = spec.land[q];
  const mean = f => Array.from({ length: nz }, (_, k) => { let s = 0; for (let q = k * A; q < (k + 1) * A; q++) s += f[q]; return s / A; }), th = mean(a.th); for (let k = 1; k < nz; k++) th[k] = Math.max(th[k], th[k - 1]);
  cfg.prof = { th, qv: mean(a.qv), u: Array(nz).fill(0), v: Array(nz).fill(0) }; let ps = 0, ts = 0; for (let q = 0; q < A; q++) { ps += a.ps[q]; ts += a.ts[q]; } cfg.par.PS = ps / A; cfg.par.TS = ts / A; cfg.frow = spec.frow; files.t0 = a.time; return a;
}
async function nextEdges(cpu, card) {                      // load the following time once the run has reached the one in use
  if (files.at >= files.last) return Infinity;
  const first = files.edge === undefined; files.at++; const a = await air(files.d, files.spec, files.at), A = files.spec.nx * files.spec.ny; for (let q = 0; q < A; q++) if (!Number.isFinite(a.land[q])) a.land[q] = files.spec.land[q];
  const t = (a.time - files.t0) / 1000; cpu.next(a, t, first); cpu.edge = [files.edge ?? 0, t]; files.edge = t; card?.targets(cpu); return t;
}

async function start({ cfg, device, steps, every, id, data, resume }) {
  run = null; engine?.free(); engine = null; files = null;
  await loadCpu(BASE);
  const o = await open(cfg, device, data, resume), done = resume?.steps || 0; engine = o.engine;
  const me = run = { cfg, steps, every, id, done, from: done, busy: 0, paused: false, land: data ? o.cpu.land() : null, data };
  await frame(me);
  let last = 0;
  while (me.done < steps && run === me) {
    if (me.paused) { post("paused", { id }); await new Promise(r => wait = r); continue; }
    if (me.done * cfg.dt >= o.turn - .5 * cfg.dt) o.turn = await nextEdges(o.cpu, o.card);
    const t = performance.now(), rate = me.busy ? (me.done - me.from) / me.busy : 0, quarter = Math.max(1, Math.round(rate * 200)), until = o.turn === Infinity ? steps : Math.max(1, Math.ceil(o.turn / cfg.dt - 1e-6) - me.done);
    const n = Math.min(steps - me.done, every - me.done % every, quarter, until);
    await engine.step(n);
    me.done += n; me.busy += performance.now() - t;
    if (me.done % every === 0 || me.done === steps) { const d = await frame(me); if (!d.ok) throw new Error("unstable"); }
    if (performance.now() - last > 200) { last = performance.now(); post("progress", { id, done: me.done, from: me.from, steps, busy: me.busy / 1000 }); }
    await pause();                                       // let a stop or pause request in
  }
  if (run === me) post("done", { id, busy: me.busy / 1000 });
}

self.onmessage = async ({ data: m }) => {
  try {
    if (m.cmd === "look") { const d = await describe(m.blobs); post("looked", d.kind === "restart" ? { kind: d.kind, config: d.config, time: d.time, saved: await saved(d), rest: d.rest } : d.kind === "text" ? d : { kind: d.kind, label: d.label, times: d.steps.map(s => s.t), centre: d.centre, dx: d.dx, nx: d.nx, ny: d.ny, levels: d.levels, hill: d.hill, box: box(d) }); }
    else if (m.cmd === "check") await check(m);
    else if (m.cmd === "start") await start(m);
    else if (m.cmd === "single") await single(m);
    else if (m.cmd === "pause" && run) run.paused = true;
    else if (m.cmd === "resume" && run) { run.paused = false; wait?.(); }
    else if (m.cmd === "stop") { run = null; wait?.(); }
    else if (m.cmd === "state" && engine && run) {
      const cfg = run.cfg, all = m.restart ? ["rho", "U", "V", "W", "T", ...Array.from({ length: layout(cfg).count }, (_, i) => `q${i}`), "rain", ...(cfg.kind === 2 ? MAPS.filter(n => n !== "rain").map(n => "m:" + n) : [])] : NEEDED(cfg);
      post("state", { restart: !!m.restart, cfg, steps: run.done, every: run.every, time: run.done * cfg.dt, fields: await engine.read(all), base: engine.base, layout: layout(cfg), data: run.data ? { spec: run.data.spec, first: run.data.first, last: run.data.last } : null, t0: files?.t0 });
    }
  } catch (e) { post("failed", { cmd: m.cmd, id: m.id, message: /memory|allocat|RangeError|grow/i.test(e.name + e.message) ? "memory" : e.message }); }
};
function box(d) { let a = 90, b = -90; for (const v of d.lat) { if (v < a) a = v; if (v > b) b = v; } const c = d.centre[1]; let w = 0, e = 0; for (const v of d.lon) { const x = ((v - c + 540) % 360) - 180; if (x < w) w = x; if (x > e) e = x; } return { south: a, north: b, west: c + w, east: c + e }; }
// a saved run, as the engine stores it
async function saved({ file, config }) {
  const o = { fields: {}, maps: {}, steps: config.steps }, get = async n => { const v = file.vars[n]; if (!v) throw new Error(`the saved run lacks ${n}`); return Float32Array.from(await v.read()); };
  for (const n of config.fields) o.fields[n] = await get("raw_" + n); for (const n of config.maps) o.maps[n] = await get("map_" + n); return o;
}
