// Turn model fields into small byte volumes for the 3-D view, and into slices for the maps.

// four bytes a voxel: cloud, rain, rising air, sinking air. Full scale: 6 g/kg, 12 g/kg, 40 m/s, 20 m/s.
export function volume(cfg, f, base, maxSide = 128) {
  const { nx, ny, nz } = cfg, s = Math.max(1, Math.ceil(nx / maxSide)), mx = Math.floor(nx / s), my = Math.floor(ny / s), L = nx * ny, d = new Uint8Array(mx * my * nz * 4), b = v => v < 0 ? 0 : v > 255 ? 255 : v;
  for (let k = 0, o = 0; k < nz; k++) {
    const r = 1 / base[1][k];
    for (let j = 0; j < my; j++) for (let i = 0; i < mx; i++, o += 4) {
      let c = 0, q = 0, w = 0;
      for (let y = 0; y < s; y++) for (let x = 0; x < s; x++) { const a = k * L + (j * s + y) * nx + i * s + x; c += f.qc[a]; q += f.qr[a]; w += f.W[a] + f.W[a + L]; }
      const n = r / (s * s); c *= n; q *= n; w *= n / 2;
      d[o] = b(c * 1e3 / 6 * 255); d[o + 1] = b(q * 1e3 / 12 * 255); d[o + 2] = b(w / 40 * 255); d[o + 3] = b(-w / 20 * 255);
    }
  }
  return { nx: mx, ny: my, nz, data: d };
}

const plane = (nx, ny, get) => { const v = new Float32Array(nx * ny); for (let j = 0, o = 0; j < ny; j++) for (let i = 0; i < nx; i++) v[o++] = get(i, j); return { nx, ny, v }; };

export function slices(cfg, f, base) {
  const { nx, ny, nz, lz, kind } = cfg, L = nx * ny, rho = (a, k) => base[1][k] + f.rho[a], w = (a, k) => { const at = m => f.W[m * L + a] / (m <= 0 || m >= nz ? 1 : .5 * (rho(m * L + a, m) + rho((m - 1) * L + a, m - 1))); return .5 * (at(k) + at(k + 1)); };
  if (kind === 0) return { theta: plane(nx, nz, (i, k) => (f.T[k * L + i] - base[2][k] * f.rho[k * L + i]) / rho(k * L + i, k)), w: plane(nx, nz, (i, k) => w(i, k)) };
  const k5 = Math.round(5000 / (lz / nz)), w5 = plane(nx, ny, (i, j) => { const a = j * nx + i; return f.W[k5 * L + a] / (.5 * (rho(k5 * L + a, k5) + rho((k5 - 1) * L + a, k5 - 1))); });
  let best = 0; w5.v.forEach((v, a) => { if (v > w5.v[best]) best = a; });
  const J = Math.floor(best / nx);                       // the row that holds the strongest updraft
  return { w5, rain: { nx, ny, v: Float32Array.from(f.rain) }, w_xz: plane(nx, nz, (i, k) => w(J * nx + i, k)), qr_xz: plane(nx, nz, (i, k) => 1e3 * f.qr[k * L + J * nx + i] / rho(k * L + J * nx + i, k)) };
}

export function diagnose(cfg, f, base) {
  const { nx, ny, nz, lx, ly, lz, dt } = cfg, L = nx * ny, dx = lx / nx, dy = ly / ny, dz = lz / nz;
  let wmax = 0, wmin = 0, cr = 0, m = 0, q = 0, tot = 0, ok = true, xmax = 0;
  for (let k = 0; k < nz; k++) for (let a = 0; a < L; a++) {
    const c = k * L + a, r = base[1][k] + f.rho[c], w = f.W[c + L] / (k + 1 < nz ? .5 * (r + base[1][k + 1] + f.rho[c + L]) : 1), C = Math.abs(f.U[c]) / r / dx + Math.abs(w) / dz + (ny > 1 ? Math.abs(f.V[c]) / r / dy : 0);
    if (!(C < 1e9) || !(Math.abs(f.T[c]) < 1e9)) ok = false;
    if (w > wmax) wmax = w; if (w < wmin) wmin = w; if (C > cr) cr = C;
    m += f.rho[c]; if (f.qv) q += f.qv[c] + f.qc[c] + f.qr[c];
    const x = Math.abs(f.T[c]) / (base[1][k] * base[2][k]); if (x > xmax) xmax = x;
  }
  for (let k = 0; k < nz; k++) tot += base[1][k] * L;
  let rain = 0, rmax = 0;
  if (f.rain) for (const v of f.rain) { rain += v; if (v > rmax) rmax = v; }
  return { wmax, wmin, courant: cr * dt, mass: m / tot, water: q * dx * dy * dz + rain * dx * dy, rainmax: rmax, ok: ok && xmax < .15 };
}
export const NEEDED = kind => kind ? ["rho", "U", "V", "W", "T", "qv", "qc", "qr", "rain"] : ["rho", "U", "V", "W", "T"];
