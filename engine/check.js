// The visitor's check: run two short cases with known answers and compare. The answer key was computed by the PyTorch model in
// double precision (scripts/make_web_assets.py). The storm lasts 40 minutes, long enough for rain to fall.
const KEYS = { storm: ["W", "qv", "qc", "qr"], outflow: ["W", "T"], full: ["W", "T", "qc", "qr", "qi", "qs", "qg", "q6", "q9", "q10"], land: ["W", "T", "qc", "qr", "qi", "qs", "qg", "q6", "q9"], sea: ["U", "W", "T", "qc", "qr", "qi", "qg"] };
export const config = ([kind, nx, ny, nz, lx, ly, lz, dt, a, b, c, K, Ks, neural, interval]) => ({ kind, nx, ny, nz, lx, ly, lz, dt, a, b, c, K, Ks, neural, interval });
export const fullConfig = m => ({ ...config(m.init), par: m.par, prof: m.prof });

let key;
export async function loadKey(base) {
  const [m, b] = await Promise.all(["reference.json", "reference.bin"].map(async n => { const r = await fetch(new URL(n, base)); if (!r.ok) throw new Error(`${n} could not be loaded`); return n.endsWith("json") ? r.json() : r.arrayBuffer(); }));
  key = { m, v: new Float32Array(b) };
  return m;
}
// largest error of any field, relative to that field's peak
export async function compare(engine, name) {
  let o = 0, worst = 0;
  for (const n of Object.keys(KEYS)) { if (n === name) break; o += key.m[n].sizes.reduce((a, b) => a + b, 0); }
  await engine.step(key.m[name].steps);
  const got = await engine.read(KEYS[name]);
  KEYS[name].forEach((f, q) => {
    const n = key.m[name].sizes[q], a = got[f]; let d = 0, p = 0;
    for (let i = 0; i < n; i++) { const e = Math.abs(a[i] - key.v[o + i]); d = e > d || e !== e ? e : d; p = Math.max(p, Math.abs(key.v[o + i])); }
    o += n; worst = !(d / p <= worst) ? d / p : worst;
  });
  const limit = engine.name === "gpu" && key.m[name].gpu_limit || key.m[name].limit; return { error: worst, limit, ok: worst <= limit };
}
