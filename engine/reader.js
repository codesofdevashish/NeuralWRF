// Understands what is in the visitor's files and puts the air on the model's grid.
import { openFile, values } from "./files.js";
const G = 9.81, RD = 287, CP = 1004.5, KAPPA = RD / CP, D2R = Math.PI / 180, RE = 6371229;
const NAMES = { t: ["t", "T", "temperature", "ta", "air", "TMP"], q: ["q", "Q", "specific_humidity", "hus", "shum", "SPFH"], r: ["r", "RH", "rh", "relative_humidity", "hur", "rhum"], u: ["u", "U", "u_component_of_wind", "ua", "uwnd", "UGRD"], v: ["v", "V", "v_component_of_wind", "va", "vwnd", "VGRD"], z: ["z", "Z", "geopotential", "gh", "zg", "hgt", "HGT", "geopotential_height"],
  lat: ["latitude", "lat", "XLAT", "nav_lat"], lon: ["longitude", "lon", "XLONG", "nav_lon"], lev: ["pressure_level", "level", "plev", "isobaricInhPa", "lev", "isobaric", "levels"], time: ["valid_time", "time", "Time"], msl: ["msl", "mean_sea_level_pressure", "slp", "prmsl", "PRMSL"], sp: ["sp", "surface_pressure", "ps"], sst: ["sst", "sea_surface_temperature", "SST", "tos"], skt: ["skt", "skin_temperature", "ts"], lsm: ["lsm", "land_sea_mask", "land", "LANDMASK"] };
const find = (vars, k) => NAMES[k].map(n => vars[n]).find(Boolean);

function clockOf(v, a) {                                   // "hours since 1900-01-01" and its relatives, as milliseconds
  const m = /^(second|sec|s|minute|min|hour|hr|h|day|d)s?\s+since\s+(\d{1,4})-(\d{1,2})-(\d{1,2})(?:[T ]+(\d{1,2}):(\d{1,2})(?::([\d.]+))?)?/i.exec(String(v.attrs.units || "")); if (!m) return null;
  const f = { s: 1e3, m: 6e4, h: 36e5, d: 864e5 }[m[1][0].toLowerCase()], t0 = Date.UTC(+m[2], +m[3] - 1, +m[4], +(m[5] || 0), +(m[6] || 0), +(m[7] || 0)); return Array.from(a, x => t0 + x * f);
}

export async function describe(blobs) {
  const files = []; for (const b of blobs) { const f = await openFile(b); if (!f) return { kind: "text", text: await b.text() }; files.push(f); }
  const mine = files.findIndex(f => f.attrs.neuralwrf_config); if (mine >= 0) return { kind: "restart", file: files[mine], config: JSON.parse(files[mine].attrs.neuralwrf_config), time: +files[mine].attrs.simulated_time_s, rest: blobs.filter((_, i) => i !== mine) };
  const wrf = files.filter(f => f.vars.PH && f.vars.PHB && f.vars.QVAPOR && f.vars.XLAT);
  if (wrf.length) {
    const steps = []; for (const f of wrf) { const n = f.vars.PH.shape[0], tv = f.vars.Times; let text = null; if (tv) { const a = await tv.read(), w = tv.shape[1], c = Array.from(a).flat(2), whole = c.map(x => typeof x === "string" ? x : String.fromCharCode(Number(x))).join(""); text = Array.from({ length: n }, (_, i) => whole.slice(i * w, (i + 1) * w));  } for (let i = 0; i < n; i++) { const t = text && Date.parse(text[i].slice(0, 19).replace("_", "T") + "Z"); steps.push({ f, i, t: Number.isFinite(t) ? t : i * 36e5 }); } }
    steps.sort((a, b) => a.t - b.t); const f = wrf[0], [, ny, nx] = f.vars.XLAT.shape, lat = await values(f.vars.XLAT, [0, 0, 0], [1, ny, nx]), lon = await values(f.vars.XLONG, [0, 0, 0], [1, ny, nx]), h = f.vars.HGT ? await values(f.vars.HGT, [0, 0, 0], [1, ny, nx]) : null, c = (ny >> 1) * nx + (nx >> 1);
    return { kind: "wrf", steps, nx, ny, lat, lon, regular: false, centre: [lat[c], lon[c]], dx: +f.attrs.DX || dist(lat[c], lon[c], lat[c + 1], lon[c + 1]), levels: f.vars.QVAPOR.shape[1], hill: h ? Math.max(...h) : 0, label: `WRF ${String(f.attrs.TITLE || "").match(/V[\d.]+/)?.[0] || ""}`.trim() };
  }
  const main = files.find(f => find(f.vars, "t") && find(f.vars, "u") && find(f.vars, "v") && find(f.vars, "lev") && find(f.vars, "z")); 
  if (!main) { const have = files.flatMap(f => Object.keys(f.vars)).slice(0, 14).join(", "); throw new Error(`These files do not hold what a start needs: temperature, wind, humidity and height on pressure levels, or a WRF output or input file. Found: ${have || "nothing"}`); }
  if (!find(main.vars, "q") && !find(main.vars, "r")) throw new Error("Humidity is missing: add specific humidity (q) or relative humidity (r).");
  const lat = await values(find(main.vars, "lat")), lon = await values(find(main.vars, "lon")), lv = find(main.vars, "lev"), raw = await values(lv), pa = Math.max(...raw) > 2000, p = raw.map(x => pa ? x : x * 100);
  if (find(main.vars, "lat").shape.length !== 1) throw new Error("Pressure-level files need a regular latitude-longitude grid.");
  const tv = find(main.vars, "time"), four = find(main.vars, "t").shape.length === 4, times = tv ? clockOf(tv, await tv.read()) : null, n = four ? find(main.vars, "t").shape[0] : 1, steps = Array.from({ length: n }, (_, i) => ({ f: main, i, t: times?.[i] ?? i * 36e5 }));
  return { kind: "levels", steps, files, four, p, nx: lon.length, ny: lat.length, lat, lon, regular: true, centre: [lat[lat.length >> 1], ((lon[lon.length >> 1] + 540) % 360) - 180], dx: Math.abs(lat[1] - lat[0]) * 111195, levels: p.length, hill: 0, label: "Pressure-level data" };
}
const dist = (a, b, c, d) => { const x = Math.sin((c - a) * D2R / 2) ** 2 + Math.cos(a * D2R) * Math.cos(c * D2R) * Math.sin((d - b) * D2R / 2) ** 2; return 2 * RE * Math.asin(Math.sqrt(x)); };
// a point x east and y north of the centre, by great circles
export function place(lat0, lon0, x, y) { const c = Math.hypot(x, y) / RE; if (c < 1e-12) return [lat0, lon0]; const s0 = Math.sin(lat0 * D2R), c0 = Math.cos(lat0 * D2R), sy = y / (c * RE), sx = x / (c * RE), lat = Math.asin(Math.cos(c) * s0 + sy * Math.sin(c) * c0); return [lat / D2R, lon0 + Math.atan2(sx * Math.sin(c), c0 * Math.cos(c) - sy * s0 * Math.sin(c)) / D2R]; }

/* the air of one time on the model grid: { th, qv, u, v } (k, j, i), { ps, ts, land } (j, i), and how much of the area the file covers */
export async function air(d, spec, step) {
  const { nx, ny, nz, dx, lz, lat0, lon0 } = spec, S = d.steps[step], A = nx * ny, fi = new Float32Array(A), fj = new Float32Array(A), turn = new Float32Array(A); let outside = 0;
  let lon180 = d.regular && d.lon[d.lon.length - 1] > 180; const wrapLon = l => lon180 ? (l + 720) % 360 : ((l + 540) % 360) - 180, dl = d.regular ? d.lon[1] - d.lon[0] : 0, dp = d.regular ? d.lat[1] - d.lat[0] : 0, ring = d.regular && Math.abs(Math.abs(dl) * d.nx - 360) < Math.abs(dl) * 1.5;
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const [la, lo] = place(lat0, lon0, (i + .5 - nx / 2) * dx, (j + .5 - ny / 2) * dx), a = j * nx + i; let x, y; turn[a] = (((lo - lon0 + 540) % 360) - 180) * D2R * Math.sin(la * D2R);
    if (d.regular) { x = (wrapLon(lo) - d.lon[0]) / dl; if (x < -.5 && ring) x += d.nx; y = (la - d.lat[0]) / dp; }
    else { x = i ? fi[a - 1] : j ? fi[a - nx] : d.nx / 2; y = i ? fj[a - 1] : j ? fj[a - nx] : d.ny / 2; for (let it = 0; it < 12; it++) { const I = Math.max(0, Math.min(d.nx - 2, Math.floor(x))), J = Math.max(0, Math.min(d.ny - 2, Math.floor(y))), c = J * d.nx + I, lx = d.lon[c + 1] - d.lon[c], ly = d.lon[c + d.nx] - d.lon[c], px = d.lat[c + 1] - d.lat[c], py = d.lat[c + d.nx] - d.lat[c], ex = ((lo - d.lon[c] + 540) % 360) - 180, ey = la - d.lat[c], det = lx * py - ly * px, nxx = I + (ex * py - ly * ey) / det, nyy = J + (lx * ey - ex * px) / det; const m = Math.abs(nxx - x) + Math.abs(nyy - y); x = nxx; y = nyy; if (m < 1e-3) break; x = Math.max(-5, Math.min(d.nx + 4, x)); y = Math.max(-5, Math.min(d.ny + 4, y)); } }
    if (x < -.51 || y < -.51 || x > d.nx - .49 && !ring || y > d.ny - .49) outside++; fi[a] = Math.max(0, Math.min(d.nx - (ring ? 1e-3 : 1.001), x)); fj[a] = Math.max(0, Math.min(d.ny - 1.001, y));
  }
  const lo = a => { let m = Infinity; for (const v of a) if (v < m) m = v; return m; }, hi = a => { let m = -Infinity; for (const v of a) if (v > m) m = v; return m; }, i0 = ring ? 0 : Math.floor(lo(fi)), i1 = ring ? d.nx - 1 : Math.min(d.nx - 1, Math.floor(hi(fi)) + 1), j0 = Math.floor(lo(fj)), j1 = Math.min(d.ny - 1, Math.floor(hi(fj)) + 1), bx = i1 - i0 + 1, by = j1 - j0 + 1, B = bx * by;
  const V = S.f.vars, z = k => (k + .5) * lz / nz, col = { th: new Float32Array(B * nz), qv: new Float32Array(B * nz), u: new Float32Array(B * nz), v: new Float32Array(B * nz) }, ps = new Float32Array(B), ts = new Float32Array(B).fill(NaN), land = new Float32Array(B).fill(NaN), sst = new Float32Array(B).fill(NaN);
  let P, T, Q, U, Vv, Z, K, get2;
  if (d.kind === "wrf") {
    K = d.levels; const b3 = (n, k = K, y = 0, x = 0) => values(V[n], [S.i, 0, j0, i0], [1, k, by + y, bx + x]), pt = await b3("T"), pp = await b3("P"), pB = await b3("PB"), ph = await b3("PH", K + 1), phb = await b3("PHB", K + 1), us = await b3("U", K, 0, 1), vs = await b3("V", K, 1, 0); Q = await b3("QVAPOR"); P = pp.map((v, c) => v + pB[c]); T = pt.map((v, c) => (v + 300) * Math.pow(P[c] / 1e5, KAPPA));
    Z = new Float32Array(B * K); U = new Float32Array(B * K); Vv = new Float32Array(B * K); const g2 = async n => V[n] ? values(V[n], [S.i, j0, i0], [1, by, bx]) : null, sa = await g2("SINALPHA"), ca = await g2("COSALPHA");
    for (let k = 0; k < K; k++) for (let j = 0; j < by; j++) for (let i = 0; i < bx; i++) { const c = k * B + j * bx + i, a = j * bx + i, s = sa?.[a] || 0, o = ca?.[a] ?? 1, x = .5 * (us[k * by * (bx + 1) + j * (bx + 1) + i] + us[k * by * (bx + 1) + j * (bx + 1) + i + 1]), y = .5 * (vs[k * (by + 1) * bx + j * bx + i] + vs[k * (by + 1) * bx + (j + 1) * bx + i]); Z[c] = .5 * (ph[c] + phb[c] + ph[c + B] + phb[c + B]) / G; U[c] = x * o - y * s; Vv[c] = y * o + x * s; }
    const tk = await g2("TSK"), ss = await g2("SST"), lm = await g2("LANDMASK"); if (tk) ts.set(tk); if (ss) for (let a = 0; a < B; a++) if (ss[a] > 270) sst[a] = ss[a]; if (lm) land.set(lm);
  } else {
    const down = d.p[0] > d.p[d.p.length - 1], order = Array.from(d.p.keys()); if (!down) order.reverse(); K = order.length; const b3 = async v => { const a = await values(v, d.four ? [S.i, 0, j0, i0] : [0, j0, i0], d.four ? [1, K, by, bx] : [K, by, bx]); if (down) return a; const o = new Float32Array(a.length); order.forEach((s, k) => o.set(a.subarray(s * B, (s + 1) * B), k * B)); return o; };
    T = await b3(find(V, "t")); if (hi(T.subarray(0, B)) < 100) T = T.map(v => v + 273.15); U = await b3(find(V, "u")); Vv = await b3(find(V, "v")); const zv = find(V, "z"); Z = await b3(zv); if (/m\*\*2|m2|m\^2/.test(String(zv.attrs.units)) || hi(Z) > 6e4) Z = Z.map(v => v / 9.80665);
    P = new Float32Array(B * K); order.forEach((s, k) => P.fill(d.p[s], k * B, (k + 1) * B)); const qv = find(V, "q"); if (qv) { Q = (await b3(qv)).map(v => Math.max(v, 0) / (1 - Math.max(v, 0))); if (hi(Q.subarray(0, B)) > .1) Q = Q.map(v => v / 1000); } else { Q = await b3(find(V, "r")); const pc = hi(Q) > 1.5 ? .01 : 1; Q = Q.map((v, c) => { const e = Math.max(v, 0) * pc * 611.2 * Math.exp(17.67 * (T[c] - 273.15) / (T[c] - 29.65)); return .622 * e / Math.max(P[c] - e, 1); }); }
    const near = async k => { for (const f of d.files) { const v = find(f.vars, k); if (!v || v.shape.length < 2) continue; const n = v.shape.length, la = find(f.vars, "lat"), ln = find(f.vars, "lon"); if (v.shape[n - 1] !== d.nx || v.shape[n - 2] !== d.ny || n === 4) continue; if (la && Math.abs((await values(la))[0] - d.lat[0]) > 1e-3) continue; const it = n === 3 ? Math.min(S.i, v.shape[0] - 1) : 0; return values(v, n === 3 ? [it, j0, i0] : [j0, i0], n === 3 ? [1, by, bx] : [by, bx]); } return null; };
    get2 = near; const a = await near("sst"), b = await near("skt"), c = await near("lsm"); if (a) for (let q = 0; q < B; q++) if (a[q] > 0 && a[q] < 60) a[q] += 273.15; if (a) sst.set(a); if (b) ts.set(b); if (c) land.set(c.map(v => v > .5 ? 1 : 0)); if (!c && a) for (let q = 0; q < B; q++) land[q] = Number.isFinite(a[q]) ? 0 : 1;
  }
  const msl = get2 ? await get2("msl") : null; let bad = 0;
  for (let b = 0; b < B; b++) {
    let k0 = 0; while (k0 < K - 1 && !(Number.isFinite(T[k0 * B + b]) && Number.isFinite(U[k0 * B + b]) && Number.isFinite(Z[k0 * B + b]))) k0++; const at = (F, k) => F[k * B + b]; if (k0 >= K - 3) { bad++; }
    let kb = k0; for (let k = 0, m = k0; k < nz; k++) {
      const h = z(k); while (m < K - 2 && at(Z, m + 1) < h) m++; const z0 = at(Z, m), z1 = at(Z, m + 1), f = (h - z0) / (z1 - z0), c = k * B + b, g = Math.max(0, Math.min(1, f)); let t = at(T, m) + g * (at(T, m + 1) - at(T, m)), p;
      if (f < 0) { t += .0065 * (z0 - h); p = at(P, m) * Math.exp(G * (z0 - h) / (RD * .5 * (t + at(T, m)))); } else if (f > 1) p = at(P, m + 1) * Math.exp(-G * (h - z1) / (RD * t)); else p = Math.exp(Math.log(at(P, m)) * (1 - f) + Math.log(at(P, m + 1)) * f);   // below the lowest level the air warms by 6.5 K per km
      col.th[c] = t * Math.pow(1e5 / p, KAPPA); col.qv[c] = Math.max(0, at(Q, m) + g * (at(Q, m + 1) - at(Q, m))); col.u[c] = at(U, m) + g * (at(U, m + 1) - at(U, m)); col.v[c] = at(Vv, m) + g * (at(Vv, m + 1) - at(Vv, m));
    }
    const tb = at(T, kb) + .0065 * at(Z, kb), tm = .5 * (tb + at(T, kb)) * (1 + .608 * at(Q, kb)); ps[b] = msl && Number.isFinite(msl[b]) ? msl[b] : at(P, kb) * Math.exp(G * at(Z, kb) / (RD * tm)); if (!Number.isFinite(ts[b])) ts[b] = tb; if (Number.isFinite(sst[b]) && land[b] !== 1) ts[b] = sst[b];
  }
  if (bad > .02 * B) throw new Error("too many missing values in this area");
  const out = { th: new Float32Array(A * nz), qv: new Float32Array(A * nz), u: new Float32Array(A * nz), v: new Float32Array(A * nz), ps: new Float32Array(A), ts: new Float32Array(A), land: new Float32Array(A) };
  for (let a = 0; a < A; a++) {
    const x = fi[a] - i0, y = fj[a] - j0, I = Math.min(Math.floor(x), bx - (ring ? 1 : 2)), J = Math.min(Math.floor(y), by - 2), f = x - I, g = y - J, I1 = ring ? (I + 1) % bx : I + 1, c = [J * bx + I, J * bx + I1, (J + 1) * bx + I, (J + 1) * bx + I1], w = [(1 - f) * (1 - g), f * (1 - g), (1 - f) * g, f * g], mixd = (F, o) => { let s = 0, t = 0; for (let n = 0; n < 4; n++) { const v = F[o + c[n]]; if (Number.isFinite(v)) { s += w[n] * v; t += w[n]; } } return t > 1e-6 ? s / t : NaN; };
    out.ps[a] = mixd(ps, 0); out.land[a] = mixd(land, 0); const wet = !(out.land[a] > .5), keep = n => Number.isFinite(sst[c[n]]) && land[c[n]] !== 1; let s = 0, t = 0; if (wet) for (let n = 0; n < 4; n++) if (keep(n)) { s += w[n] * sst[c[n]]; t += w[n]; } out.ts[a] = t > 1e-6 ? s / t : mixd(ts, 0); if (Number.isFinite(out.land[a])) out.land[a] = out.land[a] > .5 ? 1 : 0;
    const co = Math.cos(turn[a]), si = Math.sin(turn[a]);
    for (let k = 0; k < nz; k++) { const o = k * B, q = k * A + a, u = mixd(col.u, o), v = mixd(col.v, o); out.th[q] = mixd(col.th, o); out.qv[q] = mixd(col.qv, o); out.u[q] = u * co - v * si; out.v[q] = v * co + u * si; }   // north on the file's grid, turned to the model's
  }
  for (const n of ["th", "u", "v", "ps", "ts"]) for (const v of out[n]) if (!Number.isFinite(v)) throw new Error("missing values in this area");
  out.outside = outside / A; out.time = S.t; return out;
}
