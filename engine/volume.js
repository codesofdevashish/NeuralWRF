// Turn model fields into small byte volumes for the 3-D view, into maps and slices, and into numbers.
import { layout } from "./cpu.js";
const plane = (nx, ny, get) => { const v = new Float32Array(nx * ny); for (let j = 0, o = 0; j < ny; j++) for (let i = 0; i < nx; i++) v[o++] = get(i, j); return { nx, ny, v }; };
export const NEEDED = cfg => cfg.kind === 0 ? ["rho", "U", "V", "W", "T"] : cfg.kind === 1 ? ["rho", "U", "V", "W", "T", "qv", "qc", "qr", "rain"]
  : ["rho", "U", "V", "W", "T", "qv", "qc", "qr", ...(cfg.par.ICE ? ["qi", "qs", "qg"] : []), ...Array.from({ length: layout(cfg).count - layout(cfg).water }, (_, i) => `q${layout(cfg).water + i}`), "rain", ...["tsfc", "flash", "ps", "sun", "oml", "pblh", "dep", "icefall"].map(m => "m:" + m)];

// four bytes a voxel: cloud, rain and falling ice, rising air, sinking air. Full scale: 6 g/kg, 12 g/kg, 40 m/s, 20 m/s (a hurricane on a coarse grid: 1.2, 2.4, 8, 4)
export function volume(cfg, f, base, maxSide = 128) {
  const { nx, ny, nz } = cfg, s = Math.max(1, Math.ceil(Math.max(nx, ny) / maxSide)), mx = Math.floor(nx / s), my = Math.floor(ny / s), L = nx * ny, d = new Uint8Array(mx * my * nz * 4), b = v => v < 0 ? 0 : v > 255 ? 255 : v, gain = cfg.wide ? 5 : 1;
  for (let k = 0, o = 0; k < nz; k++) {
    const r = 1 / base[1][k];
    for (let j = 0; j < my; j++) for (let i = 0; i < mx; i++, o += 4) {
      let c = 0, q = 0, w = 0;
      for (let y = 0; y < s; y++) for (let x = 0; x < s; x++) { const a = k * L + (j * s + y) * nx + i * s + x; c += f.qc[a]; q += f.qr[a]; w += f.W[a] + f.W[a + L]; if (f.qi) { c += f.qi[a] + .5 * f.qs[a]; q += f.qg[a]; } }
      const n = gain * r / (s * s); c *= n; q *= n; w *= n / 2;
      d[o] = b(c * 1e3 / 6 * 255); d[o + 1] = b(q * 1e3 / 12 * 255); d[o + 2] = b(w / 40 * 255); d[o + 3] = b(-w / 20 * 255);
    }
  }
  return { nx: mx, ny: my, nz, data: d };
}

const to10 = (cfg, land) => { if (!cfg.wide) return 1; const z = land ? cfg.par.Z0 : 2e-4; return Math.log(10 / z) / Math.log(.5 * cfg.lz / cfg.nz / z); };   // from the lowest level to the standard 10 m, by the log law over sea

export function slices(cfg, f, base, land) {
  const { nx, ny, nz, lz, kind } = cfg, L = nx * ny, dz = lz / nz, rho = (a, k) => base[1][k] + f.rho[a], w = (a, k) => { const at = m => f.W[m * L + a] / (m <= 0 || m >= nz ? 1 : .5 * (rho(m * L + a, m) + rho((m - 1) * L + a, m - 1))); return .5 * (at(k) + at(k + 1)); };
  const thm = (c, k) => (base[1][k] * base[2][k] + f.T[c]) / rho(c, k), e = 461.6 / 287, th = (c, k) => thm(c, k) / (1 + e * f.qv[c] / rho(c, k)), th0 = k => base[2][k] / (1 + e * base[3][k]);
  if (kind === 0) return { theta: plane(nx, nz, (i, k) => (f.T[k * L + i] - base[2][k] * f.rho[k * L + i]) / rho(k * L + i, k)), w: plane(nx, nz, (i, k) => w(i, k)) };
  const map = a => ({ nx, ny, v: Float32Array.from(a) });
  if (cfg.wide) {
    let best = 0; f.ps.forEach((v, a) => { if (v < f.ps[best]) best = a; });
    const J = Math.floor(best / nx), spd = (i, j, k) => { const a = k * L + j * nx + i, r = rho(a, k); return Math.hypot(.5 * (f.U[a] + f.U[k * L + j * nx + (i + 1) % nx]) / r + (cfg.par.GU || 0), .5 * (f.V[a] + f.V[k * L + ((j + 1) % ny) * nx + i]) / r + (cfg.par.GV || 0)); };
    return { wind: plane(nx, ny, (i, j) => spd(i, j, 0) * to10(cfg, land?.[j * nx + i] > .5)), ps: plane(nx, ny, (i, j) => f.ps[j * nx + i] / 100), rain: map(f.rain), sst: plane(nx, ny, (i, j) => f.tsfc[j * nx + i] - cfg.par.TS), ground: plane(nx, ny, (i, j) => f.tsfc[j * nx + i] - 273.15), wind_xz: plane(nx, nz, (i, k) => spd(i, J, k)), warm_xz: plane(nx, nz, (i, k) => { const c = k * L + J * nx + i; return (th(c, k) - th0(k)) * Math.pow(base[0][k] / 1e5, 287 / 1004.5); }) };
  }
  const k5 = Math.min(nz - 1, Math.round(5000 / dz)), w5 = plane(nx, ny, (i, j) => { const a = j * nx + i; return f.W[k5 * L + a] / (.5 * (rho(k5 * L + a, k5) + rho((k5 - 1) * L + a, k5 - 1))); });
  let best = 0; w5.v.forEach((v, a) => { if (v > w5.v[best]) best = a; });
  const J = Math.floor(best / nx), out = { w5, rain: map(f.rain), w_xz: plane(nx, nz, (i, k) => w(J * nx + i, k)), qr_xz: plane(nx, nz, (i, k) => 1e3 * f.qr[k * L + J * nx + i] / rho(k * L + J * nx + i, k)) };   // the row that holds the strongest updraft
  if (kind === 2) {
    const { elec, chem } = layout(cfg);
    out.cold = plane(nx, ny, (i, j) => th(j * nx + i, 0) - th0(0));
    out.ground = plane(nx, ny, (i, j) => f.tsfc[j * nx + i] - 273.15); if (!f.qi) out.ice_xz = plane(nx, nz, () => 0);
    if (f.qi) out.ice_xz = plane(nx, nz, (i, k) => { const c = k * L + J * nx + i; return 1e3 * (f.qi[c] + f.qs[c] + f.qg[c]) / rho(c, k); });
    if (!elec) out.flash = plane(nx, ny, () => 0), out.charge_xz = plane(nx, nz, () => 0);
    if (elec) { out.flash = map(f.flash); out.charge_xz = plane(nx, nz, (i, k) => { let s = 0; for (let n = 0; n < 5; n++) s += f[`q${elec + n}`][k * L + J * nx + i]; return 1e9 * s; }); }
    if (chem) { const col = (n, g) => plane(nx, ny, (i, j) => { let s = 0; for (let k = 0; k < nz; k++) s += f[`q${chem + n}`][k * L + j * nx + i]; return s * dz * g; }); out.smoke = col(0, 1e6); out.smoke_xz = plane(nx, nz, (i, k) => { let s = 0; for (let j = 0; j < ny; j++) s += f[`q${chem}`][k * L + j * nx + i]; return s / ny * 1e9; }); out.o3_xz = plane(nx, nz, (i, k) => { const c = k * L + J * nx + i; return f[`q${chem + 3}`][c] / rho(c, k) * .02897 * 1e9; }); out.no2 = col(2, 1e6); }
  }
  return out;
}

export function diagnose(cfg, f, base, land) {
  const { nx, ny, nz, lx, ly, lz, dt, kind } = cfg, L = nx * ny, dx = lx / nx, dy = ly / ny, dz = lz / nz, wet = f.qv ? ["qv", "qc", "qr", "qi", "qs", "qg"].filter(n => f[n]) : [];
  let wmax = 0, wmin = 0, cr = 0, m = 0, q = 0, tot = 0, ok = true, xmax = 0, gust = 0, top = -1; const onSea = to10(cfg, false), onLand = to10(cfg, true);
  for (let k = 0; k < nz; k++) for (let a = 0; a < L; a++) {
    const c = k * L + a, r = base[1][k] + f.rho[c], w = f.W[c + L] / (k + 1 < nz ? .5 * (r + base[1][k + 1] + f.rho[c + L]) : 1), u = f.U[c] / r, v = f.V[c] / r, C = Math.abs(u) / dx + Math.abs(w) / dz + (ny > 1 ? Math.abs(v) / dy : 0);
    if (!(C < 1e9) || !(Math.abs(f.T[c]) < 1e9)) ok = false;
    if (w > wmax) { wmax = w; top = a; } if (w < wmin) wmin = w; if (C > cr) cr = C;
    if (k === 0) gust = Math.max(gust, (land?.[a] > .5 ? onLand : onSea) * Math.hypot(u + (kind === 2 ? cfg.par.GU || 0 : kind === 1 ? 15 : 0), v + (kind === 2 ? cfg.par.GV || 0 : 0)));
    m += f.rho[c]; for (const n of wet) q += f[n][c];
    const x = Math.abs(f.T[c]) / (base[1][k] * base[2][k]); if (x > xmax) xmax = x;
  }
  for (let k = 0; k < nz; k++) tot += base[1][k] * L;
  let rain = 0, rmax = 0;
  if (f.rain) for (const v of f.rain) { rain += v; if (v > rmax) rmax = v; }
  const o = { wmax, wmin, courant: cr * dt, mass: m / tot, water: q * dx * dy * dz + rain * dx * dy, rainmax: rmax, rainall: rain * dx * dy, gust, ok: ok && xmax < .15 };
  if (kind === 2) { let p = 1e9, t = 1e9, hot = 0; for (const v of f.ps) if (v < p) p = v; for (const v of f.tsfc) { if (v < t) t = v; if (v > hot) hot = v; } o.pmin = p / 100; o.tsfc = [t - 273.15, hot - 273.15]; o.pblh = f.pblh.reduce((a, b) => Math.max(a, b), 0); o.sun = f.sun.reduce((a, b) => Math.max(a, b), 0); let ice = 0; for (const v of f.icefall) ice += v; o.icefall = ice * dx * dy; }
  if (kind && top >= 0) {                                  // what lifts and what weighs down the strongest updraft: J/kg over the rising part of its column
    let warm = 0, moist = 0, load = 0; const e = 461.6 / 287;
    for (let k = 1; k < nz; k++) { const c = k * L + top, r = base[1][k] + f.rho[c]; if (f.W[c] <= .5) continue; const qv = f.qv[c] / r, t = (base[1][k] * base[2][k] + f.T[c]) / r / (1 + e * qv), t0 = base[2][k] / (1 + e * base[3][k]); warm += 9.81 * dz * (t / t0 - 1); moist += 9.81 * dz * .608 * (qv - base[3][k]); for (const n of wet) if (n !== "qv") load -= 9.81 * dz * f[n][c] / r; }
    o.lift = { warm, moist, load };
  }
  return o;
}
