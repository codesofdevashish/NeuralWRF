// What this computer can do, from its measured speed. The same rules as neuralwrf/app/planner.py, for browser limits.
import { CpuEngine, layout } from "./engine/cpu.js";
import { GpuEngine } from "./engine/gpu.js";
import { place } from "./engine/reader.js";
import { esat, table, toLevels, tropics, typicalStorm } from "./world.js";

const SHEAR = { label: "Wind change with height", unit: "m/s over 5 km", min: 0, max: 45, step: 1, value: 30, key: "s" }, HUMID = { label: "Humidity near the ground", unit: "g/kg", min: 8, max: 18, step: .5, value: 14, key: "q" }, PUSH = { label: "Starting warm bubble", unit: "K", min: 1, max: 5, step: .5, value: 3, key: "w" };
export const EXPERIMENTS = {
  supercell: { title: "Splitting thunderstorm", like: "WRF", kind: "storm", minutes: 120, every: 5, width: 128, spacings: [4000, 2000, 1000, 500],
    about: "Warm, humid air rises into a changing wind. The storm grows, rains and splits in two.", params: { shear: SHEAR, humidity: HUMID, push: PUSH } },
  place: { title: "Storm over a place", like: "WRF with real air", kind: "full", place: true, minutes: 180, every: 5, width: 128, spacings: [4000, 2000, 1000, 500],
    about: "Choose a spot and a day. The storm grows in the real air above it, with sun, ground, ice and the turning Earth.",
    params: { push: { ...PUSH, value: 3 }, damp: { label: "Humidity change to the real air", unit: "%", min: -40, max: 40, step: 5, value: 0, key: "d" } } },
  hurricane: { title: "Hurricane", like: "HWRF", kind: "full", place: true, minutes: 5760, every: 180, width: 1600, spacings: [50000, 25000, 12500],
    about: "A weak swirl over a warm sea. Watch it strengthen for four days while it stirs and cools the water.",
    params: { sst: { label: "Sea temperature", unit: "\u00b0C", min: 25, max: 32, step: .5, value: 29, key: "t" }, shear: { label: "Wind change with height", unit: "m/s", min: 0, max: 20, step: 1, value: 0, key: "s" }, moist: { label: "Humidity above 3 km", unit: "% of normal", min: 40, max: 120, step: 5, value: 100, key: "m" }, move: { label: "Storm moves at", unit: "m/s", min: 0, max: 10, step: 1, value: 4, key: "v" }, mixed: { label: "Depth of the warm water", unit: "m", min: 10, max: 100, step: 5, value: 40, key: "o" } } },
  lightning: { title: "Lightning storm", like: "WRF-ELEC", kind: "full", minutes: 120, every: 5, width: 128, spacings: [4000, 2000, 1000, 500],
    about: "Graupel and ice rub together, the cloud charges like a battery, and lightning strikes when the field is strong enough.", params: { shear: SHEAR, humidity: HUMID, push: PUSH } },
  air: { title: "Smoke and ozone", like: "WRF-Chem", kind: "full", minutes: 120, every: 5, width: 128, spacings: [4000, 2000, 1000, 500],
    about: "A fire and a city under a storm. See smoke lifted and washed out, and ozone eaten by exhaust and by lightning.",
    params: { smoke: { label: "Smoke from the fire", unit: "kg/s", min: 0, max: 100, step: 5, value: 20, key: "f" }, nox: { label: "Traffic exhaust (NO and NO2)", unit: "mol/s", min: 0, max: 200, step: 10, value: 50, key: "n" }, shear: { ...SHEAR, value: 20 }, humidity: HUMID, push: PUSH } },
  outflow: { title: "Cold outflow", like: "with a neural network", kind: "slice", minutes: 15, every: .5, width: 51.2, spacings: [400, 200, 100, 50],
    about: "Cold air falls out of a storm, hits the ground and spreads as a gust front.",
    params: { cold: { label: "Cold pool", unit: "K colder", min: 5, max: 16, step: 1, value: 15, key: "c" }, stability: { label: "Stability of the air", unit: "\u00d7 0.001 per s", min: 0, max: 6, step: 1, value: 0, key: "n" } } },
  data: { title: "Your own weather files", like: "WRF, HWRF or WRF-Chem", kind: "full", place: true, minutes: 360, every: 30, width: 600, spacings: [50000, 25000, 12500, 8000, 4000, 2000, 1000, 500],
    about: "Open WRF, ERA5 or other NetCDF files from your computer. Choose the area, the grid and the time step, and run your own case.",
    params: { push: { ...PUSH, min: 0, value: 0, label: "Extra warm bubble" } } },
};
export const NEURAL = [400, 200];                        // the only grids on which the learned scheme has been scored
export const defaults = name => Object.fromEntries(Object.entries(EXPERIMENTS[name].params).map(([k, v]) => [k, v.value]));

/* ---------- technical settings of the full-physics experiments. Simple view uses these defaults. ---------- */
const flag = (label, value) => ({ label, flag: true, value }), num = (label, unit, min, max, step, value) => ({ label, unit, min, max, step, value });
export const TECH = {
  "Grid and time": { width: num("West to east", "km", 16, 6000, 1, 128), height: num("South to north (0: the same)", "km", 0, 6000, 1, 0), dx: num("Your own grid spacing (0: use the list)", "m", 0, 100000, 1, 0), dts: num("Your own time step (0: automatic)", "s", 0, 180, .1, 0), nz: num("Levels", "", 20, 120, 1, 40), top: num("Height of the lid", "km", 14, 30, 1, 20), hours: num("Length of the run", "hours", .1, 240, .1, 3), out: num("A picture every (0: automatic)", "min", 0, 720, 1, 0) },
  "Processes": { ice: flag("Ice, snow and graupel (six kinds of water)", 1), elec: flag("Charge and lightning (needs ice)", 0), chem: flag("Smoke, nitrogen oxides, ozone", 0), surface: flag("Ground or sea: friction, heat and moisture", 1), sun: flag("Sunlight and ground heating", 1), cool: flag("Heat loss to space", 1), turn: flag("Rotation of the Earth", 1), ocean: flag("Sea cools as the storm stirs it", 0), open: flag("Open edges (off: air leaving on one side returns on the other)", 1) },
  "Constants": { K: num("Turbulent mixing of wind", "m\u00b2/s", 0, 20000, 50, 500), Ks: num("Turbulent mixing of heat and water", "m\u00b2/s", 0, 5000, 50, 1500), zrat: num("Vertical share of that mixing", "", 0, 1, .05, 1), brk: num("Field that starts lightning, share of 200 kV/m at the ground", "", .3, 1.5, .1, 1), z0: num("Roughness of the ground", "m", .01, 1.5, .01, .1), wet: num("Wetness of the soil", "", 0, 1, .05, .3), alb: num("Reflectivity of the ground", "", .05, .6, .05, .2), smoke: num("Smoke released in the middle", "kg/s", 0, 200, 5, 20), nox: num("Exhaust released in the middle", "mol/s", 0, 500, 10, 50), o3: num("Background ozone", "ppb", 0, 120, 5, 40), bubr: num("Radius of the warm bubble", "km", 4, 20, 1, 10), noise: num("Random warm and cool spots", "K", 0, 1, .1, 0), dp: num("Pressure drop of the first swirl", "hPa", 2, 30, .5, 11.15), rp: num("Radius of the first swirl", "km", 80, 300, 10, 200) },
};
const FLAT = Object.assign({}, ...Object.values(TECH));
export function techDefaults(name, land = true) {
  const d = Object.fromEntries(Object.entries(FLAT).map(([k, v]) => [k, v.value]));
  Object.assign(d, { width: EXPERIMENTS[name].width, hours: EXPERIMENTS[name].minutes / 60 });
  if (name === "place") Object.assign(d, { K: 500, Ks: 500, zrat: .1, sun: land ? 1 : 0 });
  if (name === "lightning") Object.assign(d, { elec: 1, surface: 0, sun: 0, turn: 0, cool: 0 });
  if (name === "air") Object.assign(d, { elec: 1, chem: 1, turn: 0, cool: 0, zrat: .5 });
  if (name === "data") Object.assign(d, { K: 0, Ks: 0, zrat: 0, ocean: 1 });
  if (name === "hurricane") Object.assign(d, { sun: 0, ocean: 1, K: 5000, Ks: 5000, zrat: 0 });
  return d;
}
const without = (...a) => k => !a.includes(k);
export const techUses = { lightning: without("dp", "rp", "o3", "ocean", "smoke", "nox"), place: without("dp", "rp"), air: without("dp", "rp", "ocean", "smoke", "nox"), hurricane: without("elec", "chem", "brk", "z0", "wet", "alb", "o3", "bubr", "noise", "sun", "smoke", "nox"), data: without("dp", "rp", "bubr", "turn", "noise") };
// a time step that the wave and flow speeds of ordinary weather allow at each grid spacing, in seconds
const STEP = [[100, .5], [1000, 5], [2000, 7.5], [4000, 7.5], [12500, 20], [25000, 36], [50000, 60], [100000, 60]];
export function usualStep(dx) { let i = 1; while (i < STEP.length - 1 && dx > STEP[i][0]) i++; const [a, p] = STEP[i - 1], [b, q] = STEP[i]; return Math.exp(Math.log(p) + Math.log(q / p) * Math.log(dx / a) / Math.log(b / a)); }
const NICE = [1, 2, 5, 10, 15, 20, 30, 60, 120, 180, 360, 720];

/* where: { lat, lon, land, day: "YYYY-MM-DD", hour (UTC), rows (sounding) or null, sst (C) } */
export function configure(name, dx, p, neural, tech, where) {
  if (name === "supercell") {
    const n = 128000 / dx, dt = Math.min(7.5, dx / 200);
    return { cfg: { name, kind: 1, nx: n, ny: n, nz: 40, lx: 128000, ly: 128000, lz: 20000, dt, a: p.push, b: p.shear, c: p.humidity / 1000, K: 500, Ks: 1500, neural: 0, interval: 1 }, steps: 7200 / dt, every: 300 / dt };
  }
  if (name === "outflow") {
    const dt = dx / 100;
    return { cfg: { name, kind: 0, nx: 51200 / dx, ny: 1, nz: 6400 / dx, lx: 51200, ly: 1000, lz: 6400, dt, a: -p.cold, b: p.stability / 1000, c: 0, K: 75, Ks: 75, neural: neural ? 1 : 0, interval: neural && dx === 400 ? 4 : 1 }, steps: Math.round((neural && dx === 400 ? 912 : 900) / dt), every: Math.max(1, Math.round((neural && dx === 400 ? 24 : 30) / dt)) };
  }
  const t = tech || techDefaults(name, where?.land ?? true), h = name === "hurricane", w = where || { lat: h ? 15 : 17.4, lon: 88, land: !h, day: "2026-05-15", hour: 7 }, own = name === "data", n = Math.round(t.width * 1000 / dx), m_ = Math.round((t.height || t.width) * 1000 / dx), lz = t.top * 1000, sq = Math.min(1, lz / t.nz / 500);
  const auto = h ? 180 : t.hours > 12 || own ? NICE.find(x => x >= t.hours * 60 / 36) || 720 : 5, span_ = Math.min(t.out || auto, t.hours * 60) * 60, dt0 = t.dts || usualStep(dx) * sq, every = Math.max(1, t.dts ? Math.round(span_ / dt0) : Math.ceil(span_ / dt0 - 1e-9)), dt = t.dts || span_ / every;   // frames fall on whole steps
  if (own) return fromFiles(dx, p, t, w, { n, m: m_, lz, dt, every });
  let rows; const sst = h ? p.sst + 273.15 : (w.sst ?? 28) + 273.15;
  if (h) rows = table(tropics(p.moist / 100), 101500, 250, lz + 1000);
  else if (name === "place") rows = (w.rows || table(typicalStorm(15, 14), 1e5)).map(r => ({ ...r, q: r.z < 12000 ? Math.min(r.q * (1 + p.damp / 100), .622 * esat(r.T) / (r.p - esat(r.T))) : r.q }));
  else rows = table(typicalStorm(p.shear, p.humidity), 1e5, 250, lz + 1000);
  const prof = toLevels(rows, t.nz, lz), z = k => (k + .5) * lz / t.nz; let gu = 0, gv = 0;
  if (h) { gu = -p.move; prof.u = prof.u.map((_, k) => p.shear * (Math.min(1, Math.max(0, (z(k) - 1500) / 10500)) - .5)); }
  else {                                                   // the grid drifts with the mean wind of the lowest 6 km, so that the storm stays in view
    let m = 0; for (let k = 0; k < t.nz && z(k) < 6000; k++, m++) { gu += prof.u[k]; gv += prof.v[k]; } gu = Math.round(gu / m); gv = Math.round(gv / m); prof.u = prof.u.map(v => v - gu); prof.v = prof.v.map(v => v - gv);
  }
  const day = Math.floor((new Date(w.day + "T00:00Z") - new Date(w.day.slice(0, 4) + "-01-01T00:00Z")) / 864e5) + 1, hour = ((w.hour + w.lon / 15) % 24 + 24) % 24, sea = h || !w.land, K = h ? Math.max(500, t.K * dx / 50000) : t.K, zrat = h ? 1 / K : Math.max(t.zrat, 1e-4);
  const par = { PS: rows[0].p * (1 + 9.81 * rows[0].z / (287 * rows[0].T)), F: t.turn ? 1.4584e-4 * Math.sin((Math.abs(w.lat) < 5 && h ? 5 * (Math.sign(w.lat) || 1) : w.lat) * Math.PI / 180) : 0, ZRAT: zrat, GU: gu, GV: gv, RIM: t.open ? Math.max(4, Math.min(8, Math.floor(Math.min(n, m_) / 16))) : 0, ICE: t.ice, ELEC: t.ice && t.elec ? 1 : 0, CHEM: t.chem,
    SFC: t.surface ? sea ? 1 : 2 : 0, TS: sea ? sst : rows[0].T, OCEAN: sea && t.ocean ? 1 : 0, OML: p.mixed ?? 50, OLAPSE: .14, Z0: t.z0, WET: t.wet, SUN: t.sun, LAT: w.lat, DAY: day, HOUR: hour, COOL: t.cool, PBLH: h ? 1000 : 0, BUB: p.push || 0, BUBR: Math.max(t.bubr * 1000, 2.5 * dx), DP: h ? t.dp * 100 : 0, RP: t.rp * 1000, ZP: 7000,
    SMOKE: p.smoke ?? (t.chem ? t.smoke : 0), NOX: p.nox ?? (t.chem ? t.nox : 0), SRC: 6000, O3: t.o3, BREAK: t.brk, LOG10: 1, ALB: t.alb, NOISE: t.noise };
  if (h) par.BUB = 0; if (h && w.lat < 0) par.F = -Math.abs(par.F);
  return { cfg: { name, wide: h, kind: 2, nx: n, ny: m_, nz: t.nz, lx: n * dx, ly: m_ * dx, lz, dt, a: 0, b: 0, c: 0, K, Ks: h ? K : t.Ks, neural: 0, interval: 1, par, prof }, steps: Math.max(1, Math.round(t.hours * 3600 / dt)), every, rows };
}
// a run that starts from the visitor's files, and whose edges follow them
function fromFiles(dx, p, t, w, { n, m, lz, dt, every }) {
  const wide = dx >= 10000, start = w.info ? w.info.times[w.first] : Date.UTC(2026, 0, 1), d = new Date(start), end = start + t.hours * 36e5, K = t.K || Math.max(500, dx / 10), Ks = t.Ks || K, hour = ((d.getUTCHours() + d.getUTCMinutes() / 60 + w.lon / 15) % 24 + 24) % 24;
  let last = w.first || 0; if (w.info) while (last < w.info.times.length - 1 && w.info.times[last] < end - 1e3) last++;
  const frow = Array.from({ length: m }, (_, j) => 1.4584e-4 * Math.sin(place(w.lat, w.lon, 0, (j + .5 - m / 2) * dx)[0] * Math.PI / 180));
  const par = { PS: 1e5, F: frow[m >> 1], ZRAT: t.zrat || (wide ? 1 / K : .1), GU: 0, GV: 0, RIM: t.open ? Math.max(4, Math.min(8, Math.floor(Math.min(n, m) / 16))) : 0, ICE: t.ice, ELEC: t.ice && t.elec ? 1 : 0, CHEM: t.chem, SFC: t.surface ? 1 : 0, TS: 300, OCEAN: t.ocean, OML: 50, OLAPSE: .14, Z0: t.z0, WET: t.wet, SUN: t.sun, LAT: w.lat, DAY: Math.floor((start + w.lon * 24e4 - Date.UTC(d.getUTCFullYear(), 0, 1)) / 864e5) + 1, HOUR: hour, COOL: t.cool, PBLH: 1000,
    BUB: p.push || 0, BUBR: Math.max(10000, 2.5 * dx), DP: 0, RP: 200000, ZP: 7000, SMOKE: t.chem ? t.smoke : 0, NOX: t.chem ? t.nox : 0, SRC: 6000, O3: t.o3, BREAK: t.brk, LOG10: 1, ALB: t.alb, NOISE: 0 };
  return { cfg: { name: "data", wide, source: true, kind: 2, nx: n, ny: m, nz: t.nz, lx: n * dx, ly: m * dx, lz, dt, a: 0, b: 0, c: 0, K, Ks, neural: 0, interval: 1, par, prof: null }, steps: Math.max(1, Math.round(t.hours * 3600 / dt)), every, data: { spec: { nx: n, ny: m, nz: t.nz, dx, lz, lat0: w.lat, lon0: w.lon, frow }, first: w.first || 0, last } };
}

/* ---------- what can be switched off to ask "did it matter?" Each entry: name, what the other version is, and how to make it ---------- */
export function factors(name, p, t, where) {
  const lower = (k, to, label, other) => p[k] > to ? { label, other, apply: (q, u) => { q[k] = to; } } : null, off = (k, label, other) => t?.[k] ? { label, other, apply: (q, u) => { u[k] = 0; } } : null;
  const L = { supercell: [lower("shear", 0, "Wind change with height", "same wind at every height"), lower("humidity", 11, "Humid air", "11 g/kg near the ground"), lower("push", 1, "Size of the push", "a 1 K bubble")],
    outflow: [lower("cold", 5, "Coldness of the pool", "a pool only 5 K colder than the air"), p.stability > 0 ? lower("stability", 0, "Stability of the air", "neutral air") : null],
    lightning: [lower("shear", 0, "Wind change with height", "same wind at every height"), lower("humidity", 11, "Humid air", "11 g/kg near the ground"), off("ice", "Ice", "no freezing"), lower("push", 1, "Size of the push", "a 1 K bubble")],
    air: [lower("shear", 0, "Wind change with height", "same wind at every height"), lower("humidity", 11, "Humid air", "11 g/kg near the ground"), off("ice", "Ice", "no freezing")],
    place: [{ label: "Wind change with height", other: "same wind at every height", apply: (q, u, w) => { w.calm = true; } }, { label: "Humidity of the air", other: "20% less moisture", apply: q => { q.damp = p.damp - 20; } }, off("ice", "Ice", "no freezing"), off("surface", "Sun and ground", "no exchange with the ground")],
    hurricane: [lower("sst", 27, "Warm sea", "27 \u00b0C"), { label: "Dry air or humid air aloft", other: p.moist > 70 ? "60% of normal" : "100% of normal", apply: q => { q.moist = p.moist > 70 ? 60 : 100; } }, { label: "Wind change with height", other: p.shear > 5 ? "none" : "12 m/s", apply: q => { q.shear = p.shear > 5 ? 0 : 12; } }, off("ocean", "Stirring of the sea", "sea stays warm")],
    data: [off("ice", "Ice", "no freezing"), off("surface", "Ground and sea", "no exchange with the surface"), off("cool", "Heat loss to space", "none"), p.push ? lower("push", 0, "Extra warm bubble", "no bubble") : null] }[name];
  return L.filter(Boolean);
}
export const METRICS = { supercell: "wmax", outflow: "gust", lightning: "flashes", air: "wmax", place: "wmax", hurricane: "wind", data: "rain" };
export const METRIC = { wmax: ["Strongest updraft", "m/s"], rain: ["Most rain at one spot", "mm"], gust: ["Strongest wind near the ground", "m/s"], wind: ["Strongest wind 10 m above the sea", "m/s"], pmin: ["Lowest pressure", "hPa"], flashes: ["Lightning flashes", ""] };
const per = (name, tech, dx) => Math.min(tech?.width ?? EXPERIMENTS[name].width, tech?.height || 1e9) * 1000 / dx, longest = (name, tech, dx) => Math.max(tech?.width ?? EXPERIMENTS[name].width, tech?.height || 0) * 1000 / dx;
// the grids on offer: at least 20 cells and at most 512 cells along each side, and the visitor's own spacing
export function ladder(name, tech) { const e = EXPERIMENTS[name]; if (e.kind !== "full") return e.spacings; const own = tech?.dx >= 50 ? tech.dx : 0; let l = e.spacings.filter(dx => (name === "data" ? per(name, tech, dx) >= 20 : per(name, tech, dx) >= 16) && longest(name, tech, dx) <= 512); if (name === "data") l = l.slice(0, 5); if (own && !l.includes(own)) l = [...l, own].sort((a, b) => b - a); return l; }
export const coarsest = (name, tech) => ladder(name, tech && { ...tech, dx: 0 })[0] ?? tech.dx;
// every combination of "yours" and "the other version", on the coarsest grid
export function cases(name, p, tech, where, most = 4) {
  const f = factors(name, p, tech, where).slice(0, most), dx = coarsest(name, tech), out = [];
  for (let m = 0; m < 1 << f.length; m++) { const q = { ...p }, u = tech ? { ...tech } : undefined, w = where ? { ...where } : undefined; if (u) u.hours = Math.min(u.hours, { hurricane: 72, data: 12 }[name] || 2); if (u) Object.assign(u, { dx: 0, dts: 0, out: 0 }); f.forEach((x, i) => { if (!(m >> i & 1)) x.apply(q, u || {}, w || {}); }); if (w?.calm) { const rows = w.rows || table(typicalStorm(15, 14), 1e5); w.rows = rows.map(r => ({ ...r, u: rows[0].u, v: rows[0].v })); } out.push(configure(name, dx, q, false, u, w)); }
  return { factors: f, runs: out };
}
// Shapley values: the average change a factor makes, over every order in which the factors could be switched on. They add up exactly.
export function shapley(n, v) {
  const fact = k => k < 2 ? 1 : k * fact(k - 1), out = Array(n).fill(0);
  for (let i = 0; i < n; i++) for (let m = 0; m < 1 << n; m++) if (!(m >> i & 1)) { let s = 0; for (let b = m; b; b &= b - 1) s++; out[i] += fact(s) * fact(n - s - 1) / fact(n) * (v[m | 1 << i] - v[m]); }
  return out;
}

function rate(t, c) {                                    // measured speed at this size, log-log between measurements
  if (c <= t[0][0]) return t[0][1] * Math.min(1, (c / t[0][0]) ** .8);
  for (let i = 1; i < t.length; i++) if (c <= t[i][0]) { const f = Math.log(c / t[i - 1][0]) / Math.log(t[i][0] / t[i - 1][0]); return Math.exp(Math.log(t[i - 1][1]) * (1 - f) + Math.log(t[i][1]) * f); }
  return t.at(-1)[1];
}

export function seconds(profile, name, cfg, steps, neural, hints = {}, device = "cpu") {
  const e = EXPERIMENTS[name], cells = cfg.nx * cfg.ny * cfg.nz, card = device === "gpu", table_ = card ? profile.gpu.speed[e.kind] : profile.cpu.speed[neural ? "neural" : e.kind];
  return cells * steps / rate(table_, cells) * (hints.calibration?.[`${device}/${name}`] || 1) * (e.kind === "full" ? card ? (8 + layout(cfg).count) / 14 : (.55 + .04 * layout(cfg).count) * 1.25 : 1) + (card ? 3 : 1);
}
export function plan(profile, name, neural, hints = {}, tech, where) {
  const e = EXPERIMENTS[name], phone = hints.phone, ram = (hints.memory || (phone ? 3 : 8)) * 2 ** 30;
  const grids = ladder(name, tech).filter(dx => !neural || NEURAL.includes(dx)).map(dx => {
    const { cfg, steps } = configure(name, dx, defaults(name), neural, tech, where), cells = cfg.nx * cfg.ny * cfg.nz, ways = [], least = Math.min(cfg.nx, e.kind === "slice" ? 99 : cfg.ny), cb = CpuEngine.bytes(cfg), gb = GpuEngine.bytes(cfg); let why = "";
    if (least < 12) return { spacing: dx, cfg, cells, steps, ok: false, reason: "The area is too small for this grid: it needs at least 12 cells along each side." };
    if (e.kind === "full" && !profile.cpu.full?.ok) why = "The full physics did not give the right answers on this processor.";
    else if (profile.cpu.ok) { if (cb < Math.min(3.2 * 2 ** 30, ram * .4)) ways.push({ seconds: seconds(profile, name, cfg, steps, neural, hints), device: "cpu", bytes: cb }); else why = `Needs ${size(cb)} of memory on the processor, more than a browser page can safely take here.`; }
    if ((e.kind === "storm" || e.kind === "full" && profile.gpu?.full?.ok && profile.gpu.speed.full?.length && GpuEngine.can(cfg)) && profile.gpu?.ok) { if (GpuEngine.bufferBytes(cfg) <= profile.gpu.limitBytes && gb < ram * .5) ways.push({ seconds: seconds(profile, name, cfg, steps, neural, hints, "gpu"), device: "gpu", bytes: gb }); else why ||= `Needs ${size(gb)} on the graphics card.`; }
    ways.sort((a, b) => a.seconds - b.seconds);
    return { spacing: dx, cfg, cells, steps, ok: ways.length > 0, reason: why || "The check found no way to run this here.", ...ways[0] };
  });
  const fits = grids.filter(g => g.ok), patience = phone ? 150 : 300;
  return { grids, choice: (fits.filter(g => g.seconds <= patience).at(-1) || fits[0])?.spacing ?? null };
}

export const spacing = m => m >= 1000 ? `${m / 1000} km` : `${m} m`;
export const size = b => b >= .95 * 2 ** 30 ? `${(b / 2 ** 30).toFixed(1)} GB` : `${Math.round(b / 2 ** 20)} MB`;
export const span = s => "about " + (s < 50 ? `${Math.max(5, 5 * Math.round(s / 5))} s` : s < 5400 ? `${Math.max(1, Math.round(s / 60))} min` : s < 172800 ? `${+(s / 3600).toFixed(1)} h` : `${Math.round(s / 86400)} days`);
