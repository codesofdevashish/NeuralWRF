// The checks a long-time WRF user would try first, on the very engine and planner that the website runs. Used by tests/test_web_stress.py.
// node tests/web_stress.mjs <name> [folder with test files]   prints one line of JSON
import fs from "node:fs";
const W = new URL("../web/", import.meta.url), file = n => { const b = fs.readFileSync(n); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); };
globalThis.fetch = async u => ({ ok: true, arrayBuffer: async () => file(new URL(u)), json: async () => JSON.parse(fs.readFileSync(new URL(u), "utf8")) });
const { loadCpu, CpuEngine, MAPS, layout } = await import(new URL("engine/cpu.js", W)), { NEEDED, diagnose } = await import(new URL("engine/volume.js", W)), P = await import(new URL("plan.js", W)), { air, describe, place } = await import(new URL("engine/reader.js", W)), { restartFile, netcdf } = await import(new URL("maps.js", W)), world = await import(new URL("world.js", W));
await loadCpu(new URL("engine/", W));
const [, , what, dir] = process.argv, blob = n => new Blob([fs.readFileSync(`${dir}/${n}`)]), max = a => a.reduce((x, y) => Math.max(x, Math.abs(y)), 0), look = async e => diagnose(e.cfg, await e.read(NEEDED(e.cfg)), e.base), setup = (name, dx, p = {}, t = {}, w) => P.configure(name, dx, { ...P.defaults(name), ...p }, false, { ...P.techDefaults(name), ...t }, w);
const all = cfg => ["rho", "U", "V", "W", "T", ...Array.from({ length: layout(cfg).count }, (_, i) => `q${i}`), "rain", ...MAPS.filter(n => n !== "rain").map(n => "m:" + n)];

// a run from files, with edges that follow them, as worker.js does it
async function fromFiles(names, dx, t, where = {}) {
  const d = await describe(names.map(blob)), info = { times: d.steps.map(s => s.t) }, w = { lat: d.centre[0], lon: d.centre[1], land: false, first: 0, info, ...where }, { cfg, steps, every, data } = P.configure("data", dx, { push: 0 }, false, { ...P.techDefaults("data"), ...t }, w), { spec } = data, A = spec.nx * spec.ny, nz = spec.nz;
  const get = async i => { const a = await air(d, spec, i); a.land.forEach((v, q) => { if (!Number.isFinite(v)) a.land[q] = 0; }); return a; }, a = await get(data.first), mean = f => Array.from({ length: nz }, (_, k) => f.subarray(k * A, (k + 1) * A).reduce((x, y) => x + y, 0) / A), th = mean(a.th); for (let k = 1; k < nz; k++) th[k] = Math.max(th[k], th[k - 1]);
  cfg.prof = { th, qv: mean(a.qv), u: Array(nz).fill(0), v: Array(nz).fill(0) }; cfg.par.PS = a.ps.reduce((x, y) => x + y, 0) / A; cfg.par.TS = a.ts.reduce((x, y) => x + y, 0) / A; cfg.frow = spec.frow;
  const e = new CpuEngine(cfg, a); let at = data.first, turn = Infinity, first = true; const next = async () => { if (at >= data.last) { turn = Infinity; return; } const b = await get(++at); turn = (b.time - a.time) / 1000; e.next(b, turn, first); first = false; }; await next();
  return { e, cfg, steps, every, spec, async run(n) { for (let s = 0; s < n;) { if (this.done * cfg.dt >= turn - .5 * cfg.dt) await next(); const q = Math.min(n - s, turn === Infinity ? n : Math.max(1, Math.ceil(turn / cfg.dt - 1e-6) - this.done)); await e.step(q); s += q; this.done += q; } }, done: 0 };
}
const TESTS = {
  // still air over flat ground must stay still: the classic test for a pressure-gradient error
  async rest() { const { cfg, steps } = setup("place", 4000, { push: 0 }, { surface: 0, sun: 0, cool: 0, hours: 6 }, { lat: 20, lon: 88, land: true, day: "2026-05-15", hour: 6, rows: world.table(z => ({ ...world.typicalStorm(0, 11)(z), u: 0, v: 0 }), 1e5) }), e = new CpuEngine(cfg); await e.step(steps); const f = await e.read(["W", "U", "V"]); return { w: max(f.W), u: Math.max(max(f.U), max(f.V)), hours: 6 }; },
  // a run cut in two and continued from its saved file must equal the run made in one go, bit for bit
  async restart() {
    const out = {}; for (const [name, dx, t] of [["lightning", 4000, {}], ["hurricane", 50000, {}], ["air", 4000, {}], ["supercell", 4000]]) {
      const { cfg } = setup(name, dx, {}, t), one = new CpuEngine(cfg), two = new CpuEngine(cfg), n = 240; await one.step(2 * n); await two.step(n);
      const names = cfg.kind === 2 ? all(cfg) : ["rho", "U", "V", "W", "T", "q0", "q1", "q2", "rain"], b = restartFile({ cfg, steps: n, every: 40, time: n * cfg.dt, fields: await two.read(names) }, "test", name), d = await describe([b]), S = { fields: {}, maps: {} };
      for (const k of d.config.fields) S.fields[k] = await d.file.vars["raw_" + k].read(); for (const k of d.config.maps) S.maps[k] = await d.file.vars["map_" + k].read();
      const three = new CpuEngine(d.config.cfg); three.restore(S.fields, S.maps, d.config.steps); await three.step(n); const x = await one.read(names), y = await three.read(names); let worst = 0; for (const k in x) { const p = max(x[k]) || 1; x[k].forEach((v, i) => worst = Math.max(worst, Math.abs(v - y[k][i]) / p)); } out[name] = worst; } return out;
  },
  // every slider at its lowest and at its highest, on the coarsest grid
  async corners() {
    const out = {}; for (const name of Object.keys(P.EXPERIMENTS).filter(n => n !== "data")) for (const end of ["min", "max"]) {
      const p = Object.fromEntries(Object.entries(P.EXPERIMENTS[name].params).map(([k, d]) => [k, d[end]])), { cfg, steps, every } = setup(name, P.EXPERIMENTS[name].spacings[0], p, { hours: name === "hurricane" ? 48 : 2 }), e = new CpuEngine(cfg); let ok = true, w = 0, c = 0; for (let n = 0; n < steps && ok; n += every) { await e.step(every); const d = await look(e); ok = d.ok; w = Math.max(w, d.wmax); c = Math.max(c, d.courant); } out[`${name} ${end}`] = { ok, wmax: +w.toFixed(1), courant: +c.toFixed(2) }; } return out;
  },
  // odd sizes, a long narrow area, many levels, own spacing and own time step
  async shapes() {
    const out = {}; for (const [n, name, t] of [["750 m, 37 x 61, lightning", "lightning", { width: 27.75, height: 45.75, dx: 750, hours: .7 }], ["100 levels", "place", { nz: 100, width: 64, hours: .7 }], ["own step 6 s", "place", { dts: 6, dx: 3333, width: 80, hours: .7 }], ["lid 30 km", "place", { top: 30, nz: 60, hours: .7 }], ["100 m", "place", { dx: 100, width: 3.2, height: 3.2, nz: 60, hours: .1, bubr: 1 }]]) {
      const { cfg, steps, every } = setup(name, t.dx || 4000, {}, t), e = new CpuEngine(cfg); let ok = true, w = 0; for (let s = 0; s < steps && ok; s += every) { await e.step(Math.min(every, steps - s)); const d = await look(e); ok = d.ok; w = Math.max(w, d.wmax); } out[n] = { ok, size: [cfg.nx, cfg.ny, cfg.nz], dt: cfg.dt, wmax: +w.toFixed(1), flashes: e.heat()[9] }; } return out;
  },
  // the same storm with shorter steps must approach one answer
  async steps() { const o = {}; for (const dt of [7.5, 3.75, 2.5]) { const { cfg, steps } = setup("lightning", 2000, {}, { elec: 0, width: 64, hours: 1.5, dts: dt }), e = new CpuEngine(cfg); let w = 0; for (let s = 0; s < steps; s += Math.round(300 / dt)) { await e.step(Math.round(300 / dt)); w = Math.max(w, (await look(e)).wmax); } o[dt] = { wmax: w, rain: (await look(e)).rainall }; } return o; },
  // how long a time step each grid bears, against the page's own choice
  async limits() { const o = {}; for (const [name, dx, hours] of [["lightning", 4000, 1.5], ["lightning", 2000, 1.5], ["lightning", 1000, .75], ["hurricane", 50000, 72], ["hurricane", 25000, 24]]) { const usual = setup(name, dx, {}, { hours, width: name === "hurricane" ? 1600 : dx * 32 / 1000 }).cfg.dt; let top = 0; for (const f of [1, 1.5, 2, 2.5, 3]) { const { cfg, steps } = setup(name, dx, {}, { hours, elec: 0, width: name === "hurricane" ? 1600 : dx * 32 / 1000, dts: usual * f }), e = new CpuEngine(cfg); let ok = true; for (let s = 0; s < steps && ok; s += 20) { await e.step(20); ok = (await look(e)).ok; } if (!ok) break; top = f; } o[`${name} ${dx}`] = { usual, bears: top }; } return o; },
  // a mirror-symmetric storm must stay mirror symmetric
  async mirror() { const { cfg } = setup("lightning", 4000, {}, { elec: 1 }), e = new CpuEngine(cfg), { nx, ny, nz } = cfg; await e.step(480); const { W } = await e.read(["W"]); let d = 0; for (let k = 0; k <= nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) d = Math.max(d, Math.abs(W[(k * ny + j) * nx + i] - W[(k * ny + ny - 1 - j) * nx + i])); return { difference: d / max(W), wmax: max(W) }; },
  // a closed box may neither gain nor lose air or water
  async closed() { const { cfg } = setup("lightning", 4000, {}, { open: 0, elec: 1 }), e = new CpuEngine(cfg), a = await look(e); await e.step(960); const b = await look(e); return { air: b.mass - a.mass, water: b.water / a.water - 1, wmax: b.wmax, rain: b.rainmax }; },
  // from an ERA5-like and a WRF-like file of the same drifting cyclone: where is the centre, how deep is it, does the air near the edges follow the file?
  async files() {
    const o = {}; for (const [n, f, hours] of [["era5", ["era.nc"], 12], ["era5 packed, NetCDF-4, two files", ["era4.nc", "sfc4.nc"], 12], ["wrf", ["wrf4.nc"], 6]]) {
      const r = await fromFiles(f, 50000, { width: n === "wrf" ? 1700 : 2000, height: n === "wrf" ? 1700 : 2000, hours, surface: 0, cool: 0 }), { nx, ny } = r.spec, eye = async () => { const { ps } = await r.e.read(["m:ps"]); let m = 1e9, x = 0, y = 0, t = 0; for (const v of ps) m = Math.min(m, v); ps.forEach((v, a) => { const g = Math.max(0, m + 400 - v); x += g * (a % nx); y += g * Math.floor(a / nx); t += g; }); return [x / t, y / t, m / 100]; }, a = await eye(); await r.run(r.steps); const b = await eye(), d = await look(r.e); o[n] = { ok: d.ok, start: a[2], end: b[2], west: (b[0] - a[0]) * 50 / (hours * 3.6), north: (b[1] - a[1]) * 50 / (hours * 3.6), gust: d.gust }; } return o;
  },
  // broken files must give a sentence, not a crash
  async broken() {
    const o = {}, era = fs.readFileSync(`${dir}/era.nc`), nc4 = fs.readFileSync(`${dir}/era4.nc`), t = async (n, blobs, spec) => { try { const d = await describe(blobs); if (d.kind === "text") o[n] = (() => { try { world.parseSounding(d.text); return "accepted"; } catch (e) { return e.message; } })(); else { await air(d, { nx: 20, ny: 20, nz: 40, dx: 5e4, lz: 2e4, lat0: 15, lon0: 88, ...spec }, 0); o[n] = "accepted"; } } catch (e) { o[n] = String(e.message ?? e); } };
    await t("cut short", [new Blob([era.subarray(0, era.length >> 2)])]); await t("only a header", [new Blob([era.subarray(0, 300)])]); await t("NetCDF-4 cut short", [new Blob([nc4.subarray(0, nc4.length >> 1)])]); await t("surface file alone", [blob("sfc4.nc")]); await t("GRIB", [new Blob(["GRIB binary and so on"])]); await t("empty", [new Blob([])]); await t("a picture", [new Blob([new Uint8Array(5000).map((_, i) => i * 37)])]); await t("words", [new Blob(["hello, this is not a sounding"])]); await t("holes", [blob("holes.nc")]); return o;
  },
  // memory must not grow from run to run
  async leak() { const s = []; for (let n = 0; n < 12; n++) { const { cfg } = setup("lightning", 4000), e = new CpuEngine(cfg); await e.step(8); e.free(); if (n % 4 === 3) { globalThis.gc?.(); await new Promise(r => setTimeout(r, 50)); s.push(process.memoryUsage().rss / 2 ** 20); } } return { mb: s.map(Math.round) }; },
};
try { console.log("RESULT " + JSON.stringify(await TESTS[what]())); process.exit(0); } catch (e) { console.log("RESULT " + JSON.stringify({ crashed: String(e?.stack || e).slice(0, 600) })); process.exit(1); }
