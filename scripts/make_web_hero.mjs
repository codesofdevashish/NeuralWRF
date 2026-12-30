// Record the storm that plays at the top of the website (1 km grid, about 40 minutes):  node scripts/make_web_hero.mjs
import fs from "node:fs";
import zlib from "node:zlib";
const W = new URL("../web/", import.meta.url), file = n => fs.readFileSync(new URL("engine/" + n, W));
globalThis.fetch = async u => ({ ok: true, arrayBuffer: async () => { const b = file(String(u).split("/").pop()); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); } });
const { loadCpu, CpuEngine } = await import("../web/engine/cpu.js"), { volume, diagnose, NEEDED } = await import("../web/engine/volume.js"), { configure, defaults } = await import("../web/plan.js");
await loadCpu(new URL("engine/", W));
const { cfg } = configure("lightning", 1000, defaults("lightning")), e = new CpuEngine(cfg), M = cfg.nx, X = 80, Z = 32, o = (M - X) / 2, frames = [], times = [];
let peak = 0;
for (let t = 0; t <= 120; t += 5) {
  if (t) await e.step(300 / cfg.dt);
  const f = await e.read(NEEDED(cfg)); peak = Math.max(peak, diagnose(cfg, f, e.base).wmax);
  if (t < 10) continue;
  const v = volume(cfg, f, e.base), d = Buffer.alloc(X * X * Z * 3 + X * X);
  let q = 0;
  for (let c = 0; c < 3; c++) for (let k = 0; k < Z; k++) for (let j = 0; j < X; j++) for (let i = 0; i < X; i++) { const x = v.data[4 * ((k * M + j + o) * M + i + o) + c], n = c < 2 ? 8 : 16; d[q++] = x < 4 ? 0 : Math.min(255, Math.round(x / n) * n); }   // coarser steps than the eye can see, for a small file
  for (let j = 0; j < X; j++) for (let i = 0; i < X; i++) d[q++] = Math.min(255, f.rain[(j + o) * M + i + o] / 60 * 255);
  frames.push(d); times.push(t);
}
const out = zlib.gzipSync(Buffer.concat(frames), { level: 9 });
fs.writeFileSync(new URL("storm.bin", W), out);
fs.writeFileSync(new URL("storm.json", W), JSON.stringify({ nx: X, ny: X, nz: Z, km: [X, X, 16], minutes: times, peak_updraft: +peak.toFixed(1), grid_m: 1000 }));
console.log(frames.length, "frames", (out.length / 1024).toFixed(0), "kB, peak", peak.toFixed(1), "m/s");
