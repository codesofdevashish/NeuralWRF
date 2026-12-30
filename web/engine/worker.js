// Background thread: checks the computer and runs the model, so that the page never freezes.
import { CpuEngine, layout, loadCpu } from "./cpu.js";
import { GpuEngine, openGpu } from "./gpu.js";
import { compare, config, fullConfig, loadKey } from "./check.js";
import { NEEDED, diagnose, slices, volume } from "./volume.js";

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
    const e = new CpuEngine(fullConfig(key.full)), f = await compare(e, "full"); out.cpu.full = { ok: f.ok, error: f.error, limit: f.limit };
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
      }
    }
  } catch (e) { out.gpu = { ok: false, reason: `The graphics card failed during the check, so it is not used. (${String(e.message).slice(0, 140)})` }; }
  out.took = (performance.now() - t0) / 1000;
  post("checked", { profile: out });
}

async function frame(r) {
  const f = await engine.read(NEEDED(r.cfg)), d = diagnose(r.cfg, f, engine.base), s = slices(r.cfg, f, engine.base), v = r.cfg.kind ? volume(r.cfg, f, engine.base) : null;
  r.first ??= d;
  d.waterChange = r.first.water ? d.water / r.first.water - 1 : 0; d.massChange = d.mass - r.first.mass;
  if (r.cfg.kind === 2) { d.heat = engine.heat(); if (r.cfg.par.ELEC) { const fl = engine.flashes(r.seen || 0); r.seen = fl.count; d.flashes = fl.count; d.field = fl.field; r.bolts = fl.list; } }
  post("frame", { id: r.id, time: r.done * r.cfg.dt, slices: s, volume: v, stats: d, bolts: r.bolts }, [...Object.values(s).map(p => p.v.buffer), ...(v ? [v.data.buffer] : [])]);
  return d;
}

// one run without pictures, for the question "did it matter?"; answers with the extremes over the run
async function single({ cfg, steps, every, id }) {
  await loadCpu(BASE);
  const e = new CpuEngine(cfg), o = { wmax: 0, gust: 0, wind: 0, rain: 0, pmin: 2000, flashes: 0 }, names = NEEDED(cfg).filter(n => !/^q\d/.test(n));
  for (let n = 0; n < steps;) { const s = Math.min(every, steps - n); await e.step(s); n += s; const d = diagnose(cfg, await e.read(names), e.base); if (!d.ok) throw new Error("unstable"); o.wmax = Math.max(o.wmax, d.wmax); o.gust = Math.max(o.gust, d.gust); if (n > steps * .6) o.wind = Math.max(o.wind, d.gust); o.rain = d.rainmax; if (d.pmin) o.pmin = Math.min(o.pmin, d.pmin); post("part", { id, share: n / steps }); }
  if (cfg.kind === 2 && cfg.par.ELEC) o.flashes = e.flashes(0).count;
  e.free(); post("answer", { id, value: o });
}

async function start({ cfg, device, steps, every, id }) {
  run = null; engine?.free(); engine = null;
  await loadCpu(BASE);
  if (device === "gpu") { gpu ||= await openGpu(); engine = await GpuEngine.create(gpu, cfg, seed(cfg)); } else engine = new CpuEngine(cfg);
  const me = run = { cfg, steps, every, id, done: 0, busy: 0, paused: false };
  await frame(me);
  let last = 0;
  while (me.done < steps && run === me) {
    if (me.paused) { post("paused", { id }); await new Promise(r => wait = r); continue; }
    const t = performance.now(), rate = me.busy ? me.done / me.busy : 0, quarter = Math.max(1, Math.round(rate * 200));
    const n = Math.min(steps - me.done, every - me.done % every, quarter);
    await engine.step(n);
    me.done += n; me.busy += performance.now() - t;
    if (me.done % every === 0) { const d = await frame(me); if (!d.ok) throw new Error("unstable"); }
    if (performance.now() - last > 200) { last = performance.now(); post("progress", { id, done: me.done, steps, busy: me.busy / 1000 }); }
    await pause();                                       // let a stop or pause request in
  }
  if (run === me) post("done", { id, busy: me.busy / 1000 });
}

self.onmessage = async ({ data: m }) => {
  try {
    if (m.cmd === "check") await check(m);
    else if (m.cmd === "start") await start(m);
    else if (m.cmd === "single") await single(m);
    else if (m.cmd === "pause" && run) run.paused = true;
    else if (m.cmd === "resume" && run) { run.paused = false; wait?.(); }
    else if (m.cmd === "stop") { run = null; wait?.(); }
    else if (m.cmd === "state" && engine && run) { const f = await engine.read(NEEDED(run.cfg)); post("state", { cfg: run.cfg, time: run.done * run.cfg.dt, fields: f, base: engine.base, layout: layout(run.cfg) }); }
  } catch (e) { post("failed", { cmd: m.cmd, id: m.id, message: /memory|allocat|RangeError|grow/i.test(e.name + e.message) ? "memory" : e.message }); }
};
