// WebAssembly engine: runs in every current browser, on one processor thread.
// A configuration is { kind, nx, ny, nz, lx, ly, lz, dt, a, b, c, K, Ks, neural, interval }; see core.c for its meaning.

export const FIELDS = { rho: 0, U: 1, V: 2, W: 3, T: 4, qv: 5, qc: 6, qr: 7 };      // conserved variables of core.c
let module, weights;

export async function loadCpu(base) {
  const get = async n => { const r = await fetch(new URL(n, base)); if (!r.ok) throw new Error(`${n} could not be loaded`); return r.arrayBuffer(); };
  if (!module) [module, weights] = await Promise.all([get("core.wasm").then(b => WebAssembly.compile(b)), get("weights.bin")]);
}

export class CpuEngine {
  constructor(cfg) {
    this.cfg = cfg;
    this.name = "cpu";
    const x = this.x = new WebAssembly.Instance(module, {}).exports;
    x._initialize();
    const { kind, nx, ny, nz, lx, ly, lz, dt, a, b, c, K, Ks, neural, interval } = cfg;
    if (x.nw_init(kind, nx, ny, nz, lx, ly, lz, dt, a, b, c, K, Ks, neural, interval)) throw new Error("out of memory");
    new Uint8Array(x.memory.buffer, x.nw_weights(), weights.byteLength).set(new Uint8Array(weights));
    this.base = [0, 1, 2, 3, 4].map(w => Float64Array.from({ length: nz }, (_, k) => x.nw_base(w, k)));   // p, rho, theta_m, qv, u
  }
  // rough count of bytes one run needs, to refuse a grid before trying it
  static bytes({ nx, ny, nz }) { return (nx + 6) * (ny > 1 ? ny + 6 : 1) * (nz + 1) * 4 * 58 + 2 ** 24; }
  async step(n) { this.x.nw_step(n); }
  async read(names) {
    const { nx, ny, nz } = this.cfg, x = this.x, SY = x.nw_layout(0), SZ = x.nw_layout(1), HY = x.nw_layout(2), out = {};
    for (const name of names) {
      if (name === "rain") { out.rain = new Float32Array(x.memory.buffer, x.nw_rain(), nx * ny).slice(); continue; }
      const levels = nz + (name === "W"), f = new Float32Array(x.memory.buffer, x.nw_field(FIELDS[name]), SZ * (nz + 1)), d = out[name] = new Float32Array(nx * ny * levels);
      for (let k = 0, o = 0; k < levels; k++) for (let j = 0; j < ny; j++, o += nx) { const r = k * SZ + (j + HY) * SY + 3; d.set(f.subarray(r, r + nx), o); }
    }
    return out;
  }
  free() { this.x = null; }
}
