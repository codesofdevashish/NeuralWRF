// WebAssembly engine: runs in every current browser, on one processor thread.
// A configuration is { kind, nx, ny, nz, lx, ly, lz, dt, a, b, c, K, Ks, neural, interval }; see core.c for its meaning.
// Kind 2 adds { par, prof }: the named switches of physics.c and the background air at the model's levels.

export const FIELDS = { rho: 0, U: 1, V: 2, W: 3, T: 4, qv: 5, qc: 6, qr: 7, qi: 8, qs: 9, qg: 10 };      // conserved variables of core.c
export const PAR = "PS F ZRAT GU GV RIM ICE ELEC CHEM SFC TS OCEAN OML OLAPSE Z0 WET SUN LAT DAY HOUR COOL PBLH BUB BUBR DP RP ZP SMOKE NOX SRC O3 BREAK LOG10 ALB NOISE".split(" ");
export const MAPS = ["rain", "tsfc", "flash", "ps", "sun", "oml", "qgnd", "pblh", "dep", "icefall", "hu", "hv", "wst", "oq"];
const DEFAULTS = { PS: 1e5, ZRAT: 1, OML: 50, OLAPSE: .14, Z0: .1, WET: .3, ALB: .2, BUBR: 1e4 };
// where the extra scalars of a kind 2 run sit: { water, elec, chem, count }
export const layout = ({ kind, par }) => { if (kind !== 2) return { water: kind ? 3 : 0, elec: 0, chem: 0, count: kind ? 3 : 0 }; const water = par.ICE ? 6 : 3, elec = par.ICE && par.ELEC ? water : 0, chem = par.CHEM ? water + (elec ? 5 : 0) : 0; return { water, elec, chem, count: water + (elec ? 5 : 0) + (chem ? 5 : 0) }; };
let module, weights;

export async function loadCpu(base) {
  const get = async n => { const r = await fetch(new URL(n, base)); if (!r.ok) throw new Error(`${n} could not be loaded`); return r.arrayBuffer(); };
  if (!module) [module, weights] = await Promise.all([get("core.wasm").then(b => WebAssembly.compile(b)), get("weights.bin")]);
}

export class CpuEngine {
  // `air` is the start on the model grid, from reader.js, when cfg.source is set
  constructor(cfg, air) {
    this.cfg = cfg;
    this.name = "cpu";
    const x = this.x = new WebAssembly.Instance(module, {}).exports;
    x._initialize();
    const { kind, nx, ny, nz, lx, ly, lz, dt, a, b, c, K, Ks, neural, interval } = cfg;
    if (kind === 2) {
      if (x.nw_room(air ? nx : 0, ny, air ? nz : 0)) throw new Error("out of memory");
      if (air) { this.fill(air); new Float32Array(x.memory.buffer, x.nw_land(), nx * ny).set(air.land); new Float32Array(x.memory.buffer, x.nw_frow(), ny).set(cfg.frow); }
      const par = { ...DEFAULTS, ...cfg.par }; for (let i = 0; i < 48; i++) x.nw_param(i, PAR[i] ? par[PAR[i]] || 0 : 0);
      [cfg.prof.th, cfg.prof.qv, cfg.prof.u, cfg.prof.v].forEach((a, w) => { for (let i = 0; i < nz; i++) x.nw_input(w, i, a[i]); });
    }
    if (x.nw_init(kind, nx, ny, nz, lx, ly, lz, dt, a, b, c, K, Ks, neural, interval)) throw new Error("out of memory");
    new Uint8Array(x.memory.buffer, x.nw_weights(), weights.byteLength).set(new Uint8Array(weights));
    this.base = [0, 1, 2, 3, 4, 5].map(w => Float64Array.from({ length: nz }, (_, k) => x.nw_base(w, k)));   // p, rho, theta_m, qv, u, v
  }
  // rough count of bytes one run needs, to refuse a grid before trying it
  static bytes(cfg) { const { nx, ny, nz } = cfg, extra = Math.max(0, layout(cfg).count - 3); return (nx + 6) * (ny > 1 ? ny + 6 : 1) * (nz + 1) * 4 * (58 + 4 * extra + (layout(cfg).elec ? 3 : 0) + (cfg.source ? 14 : 0)) + 2 ** 24; }
  fill(air) { const x = this.x, { nx, ny, nz } = this.cfg; [air.th, air.qv, air.u, air.v, air.ps, air.ts].forEach((a, w) => new Float32Array(x.memory.buffer, x.nw_load(w), w < 4 ? nx * ny * nz : nx * ny).set(a)); }
  // the next time from the files, for the edges; `seconds` after the start
  next(air, seconds, first) { if (!first) this.x.nw_advance(); this.fill(air); if (this.x.nw_target(1, seconds)) throw new Error("out of memory"); }
  target(t, m) { const p = this.x.nw_tgt(t, m), { nx, ny, nz } = this.cfg; return p ? new Float32Array(this.x.memory.buffer, p, nx * ny * nz) : null; }
  // the temperature that the ground or sea starts from or follows
  sea() { const { nx, ny, par, source } = this.cfg; return source ? new Float32Array(this.x.memory.buffer, this.x.nw_load(5), nx * ny).slice() : new Float32Array(nx * ny).fill(par.TS); }
  land() { const p = this.x.nw_land(); return p ? new Float32Array(this.x.memory.buffer, p, this.cfg.nx * this.cfg.ny).slice() : null; }
  // height of the sun, sunlight at the ground without cloud, and how far between two times of the edges
  sky(t) { const p = this.cfg.par, cz = p.SUN ? this.x.nw_cosz(p.LAT, p.DAY, (p.HOUR + t / 3600) % 24) : 0, e = this.edge; return { cz, sun: cz > 1e-3 ? 1098 * cz * Math.exp(-.057 / cz) : 0, al: e ? Math.min(1, Math.max(0, (t - e[0]) / (e[1] - e[0]))) : 0 }; }
  // put back the fields of a saved run
  restore(fields, maps, steps) {
    const { nx, ny, nz } = this.cfg, x = this.x, SY = x.nw_layout(0), SZ = x.nw_layout(1), HY = x.nw_layout(2);
    for (const [name, a] of Object.entries(fields)) { const lv = nz + (name === "W"), f = new Float32Array(x.memory.buffer, x.nw_field(FIELDS[name] ?? 5 + +name.slice(1)), SZ * (nz + 1)); for (let k = 0, o = 0; k < lv; k++) for (let j = 0; j < ny; j++, o += nx) f.set(a.subarray(o, o + nx), k * SZ + (j + HY) * SY + 3); }
    for (const [name, a] of Object.entries(maps)) new Float32Array(x.memory.buffer, x.nw_map(MAPS.indexOf(name)), nx * ny).set(a);
    x.nw_resume(steps);
  }
  async step(n) { this.x.nw_step(n); }
  async read(names) {
    const { nx, ny, nz } = this.cfg, x = this.x, SY = x.nw_layout(0), SZ = x.nw_layout(1), HY = x.nw_layout(2), out = {};
    for (const name of names) {
      if (name === "rain") { out.rain = new Float32Array(x.memory.buffer, x.nw_rain(), nx * ny).slice(); continue; }
      if (name.startsWith("m:")) { out[name.slice(2)] = new Float32Array(x.memory.buffer, x.nw_map(MAPS.indexOf(name.slice(2))), nx * ny).slice(); continue; }
      const levels = nz + (name === "W"), f = new Float32Array(x.memory.buffer, x.nw_field(FIELDS[name] ?? 5 + +name.slice(1)), SZ * (nz + 1)), d = out[name] = new Float32Array(nx * ny * levels);
      for (let k = 0, o = 0; k < levels; k++) for (let j = 0; j < ny; j++, o += nx) { const r = k * SZ + (j + HY) * SY + 3; d.set(f.subarray(r, r + nx), o); }
    }
    return out;
  }
  heat() { return Array.from({ length: 11 }, (_, i) => this.x.nw_heat(i)); }   // J by process; then flashes; then mol of NO made by lightning
  flashes(from) { const x = this.x, n = x.nw_heat(9), o = []; for (let i = Math.max(from, n - 256); i < n; i++) o.push([0, 1, 2, 3, 4].map(w => x.nw_flash(i, w))); return { count: n, list: o, field: x.nw_emax() }; }
  free() { this.x = null; }
}
