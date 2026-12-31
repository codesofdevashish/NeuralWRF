// A place on Earth: map, sounding (live, pasted or typical), storm ingredients, and settings files for the real WRF.
const G = 9.81, RD = 287, CP = 1004.5, KAPPA = RD / CP, LV = 2.5e6;
export const esat = T => 611.2 * Math.exp(17.67 * (T - 273.15) / (T - 29.65));              // Pa, Bolton 1980
const mix = (e, p) => 0.622 * e / Math.max(p - e, 1);
export const PLACES = [["Bay of Bengal", 15, 88, 1], ["Hyderabad", 17.39, 78.49, 0], ["Kolkata", 22.57, 88.36, 0], ["Chennai", 13.08, 80.27, 0], ["Arabian Sea", 15, 67, 1], ["Kathmandu", 27.72, 85.32, 0], ["Dhaka", 23.81, 90.41, 0], ["Oklahoma City", 35.47, -97.52, 0], ["Gulf of Mexico", 25, -90, 1], ["Darwin", -12.46, 130.84, 0], ["Kinshasa", -4.33, 15.31, 0], ["Manila", 14.6, 120.98, 0]];

/* ---------- typical air, for when there is no connection or no wish for one ---------- */
export function typicalStorm(shear, humidity) {           // Weisman & Klemp 1982 with the DCMIP2016 wind
  return z => { const s = Math.pow(Math.min(z, 12e3) / 12e3, 1.25); return { th: z <= 12e3 ? 300 + 43 * s : 343 * Math.exp(G * (z - 12e3) / (CP * 213)), rh: z <= 12e3 ? 1 - .75 * s : .25, qmax: humidity / 1000, u: z < 4e3 ? shear * z / 5e3 : z > 6e3 ? shear : (-.8 + 3 * z / 5e3 - 1.25 * (z / 5e3) ** 2) * shear, v: 0 }; };
}
export function tropics(moist = 1) {                        // DCMIP2016 tropical cyclone environment
  const tv0 = 302.15 * (1 + .608 * .021), ex = G / (RD * .007), pt = 101500 * Math.pow((tv0 - 105) / tv0, ex);
  return z => { const tv = tv0 - .007 * Math.min(z, 15e3), q0 = z <= 15e3 ? .021 * Math.exp(-z / 3e3) * Math.exp(-((z / 8e3) ** 2)) : 1e-11, q = q0 * (z < 1500 ? 1 : 1 + (moist - 1) * Math.min(1, (z - 1500) / 1500)), p = z <= 15e3 ? 101500 * Math.pow(tv / tv0, ex) : pt * Math.exp(G * (15e3 - z) / (RD * (tv0 - 105))); return { th: tv / (1 + .608 * q0) * Math.pow(1e5 / p, KAPPA), q: q / (1 - q), u: 0, v: 0 }; };
}
// typical air as a sounding table, so that it goes through the same path as real data
export function table(f, ps, dz = 250, top = 22000) {
  const o = []; let p = ps, last = 0, prev = null;
  for (let z = 0; z <= top; z += dz) {
    const a = f(z); let q = a.q ?? 0;
    for (let it = 0; it < 4; it++) { const tv = a.th * (1 + .608 * q), pi1 = Math.pow((prev ? prev.p : ps) / 1e5, KAPPA) - (z - last) * G / (CP * (prev ? .5 * (tv + prev.tv) : tv)); p = 1e5 * Math.pow(pi1, 1 / KAPPA); if (a.rh !== undefined) q = Math.min(a.rh * mix(esat(a.th * pi1), p), a.qmax); }
    const pi = Math.pow(p / 1e5, KAPPA); prev = { z, p, T: a.th * pi, q, u: a.u, v: a.v, tv: a.th * (1 + .608 * q) }; last = z; o.push(prev);
  }
  return o;
}

/* ---------- live weather: Open-Meteo, asked by the visitor's browser only after they press the button ---------- */
const LEVELS = [1000, 975, 950, 925, 900, 850, 800, 700, 600, 500, 400, 300, 250, 200, 150, 100, 70, 50, 30];
export function weatherUrl(lat, lon, day, now = new Date()) {
  const old = (now - new Date(day + "T12:00Z")) / 864e5 > 60, host = old ? "historical-forecast-api" : "api";
  const v = LEVELS.flatMap(p => ["temperature", "relative_humidity", "wind_speed", "wind_direction", "geopotential_height"].map(n => `${n}_${p}hPa`));
  return `https://${host}.open-meteo.com/v1/forecast?latitude=${lat.toFixed(2)}&longitude=${lon.toFixed(2)}&hourly=${["surface_pressure", "temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_direction_10m", ...v].join(",")}&models=gfs_seamless&wind_speed_unit=ms&timezone=GMT&start_date=${day}&end_date=${day}`;
}
export async function fetchWeather(lat, lon, day, hour) {
  const r = await fetch(weatherUrl(lat, lon, day), { signal: AbortSignal.timeout(25000) }); const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.reason || `the weather service answered ${r.status}`);
  const snd = fromOpenMeteo(j, hour); snd.source = `Global Forecast System via Open-Meteo, ${day} ${String(hour).padStart(2, "0")}:00 UTC`;
  try { const m = await (await fetch(`https://marine-api.open-meteo.com/v1/marine?latitude=${lat.toFixed(2)}&longitude=${lon.toFixed(2)}&hourly=sea_surface_temperature&timezone=GMT&start_date=${day}&end_date=${day}`, { signal: AbortSignal.timeout(10000) })).json(), t = m.hourly?.sea_surface_temperature?.[hour]; if (Number.isFinite(t)) snd.sst = t; } catch { }
  return snd;
}
export function fromOpenMeteo(j, hour) {
  const h = j.hourly, at = n => { const v = h?.[n]?.[hour]; return Number.isFinite(v) ? v : NaN; }, elev = j.elevation || 0, ps = at("surface_pressure") * 100, wind = (s, d) => { const a = d * Math.PI / 180; return [-s * Math.sin(a), -s * Math.cos(a)]; };
  if (!(ps > 4e4)) throw new Error("no data for that day");
  const T0 = at("temperature_2m") + 273.15, [u0, v0] = wind(at("wind_speed_10m"), at("wind_direction_10m")), rows = [{ z: 2, p: ps, T: T0, q: mix(at("relative_humidity_2m") / 100 * esat(T0), ps), u: u0, v: v0 }];
  for (const l of LEVELS) { const p = l * 100, T = at(`temperature_${l}hPa`) + 273.15, z = at(`geopotential_height_${l}hPa`) - elev, rh = Math.min(Math.max(at(`relative_humidity_${l}hPa`), 1), 100) / 100, [u, v] = wind(at(`wind_speed_${l}hPa`), at(`wind_direction_${l}hPa`)); if (p < ps - 500 && z > rows.at(-1).z + 30 && [T, z, rh, u, v].every(Number.isFinite)) rows.push({ z, p, T, q: Math.min(mix(rh * esat(T), p), .04), u, v }); }
  if (rows.length < 8 || rows.at(-1).z < 12000) throw new Error("the sounding is incomplete for that day");
  return { rows, elev };
}
// A sounding as text: University of Wyoming columns, WRF's input_sounding, or a table with named columns
export function parseSounding(text) {
  const lines = text.split(/\r?\n/).map(l => l.trim()).filter(Boolean), cut = l => l.split(/\s*[,;\t]\s*|\s+/), nums = lines.map(l => cut(l).map(Number)), dew = (td, p) => mix(esat(td + 273.15), p); let rows = [], source = "Pasted sounding";
  const add = r => { if (Object.values(r).every(Number.isFinite) && (!rows.length || r.z > rows.at(-1).z + 1)) rows.push(r); }, wind = (d, s) => { const a = d * Math.PI / 180; return [-s * Math.sin(a), -s * Math.cos(a)]; };
  const head = lines.findIndex(l => /pres|hpa|^p\b/i.test(l) && /temp|\bt\b/i.test(l) && /[,;]/.test(l)), wrf = nums.findIndex(a => a.length === 3 && a.every(Number.isFinite) && a[0] > 500 && a[0] < 1100 && a[1] > 200);
  if (head >= 0) {                                         // named columns, for example pressure,height,temperature,dewpoint,wind_direction,wind_speed
    const h = lines[head].split(/\s*[,;]\s*/).map(x => x.toLowerCase().replace(/"/g, "")), col = re => h.findIndex(x => re.test(x)), c = { p: col(/^p$|pres/), z: col(/^z$|heig|hgt|alt|geopot/), t: col(/^t$|^temp|^t_|air_temp/), td: col(/dew|dwpt|^td/), rh: col(/relh|^rh|humid/), q: col(/mixr|mixing|^qv?$/), u: col(/^u/), v: col(/^v/), d: col(/dir|drct/), s: col(/speed|sknt|spd/) };
    if (c.p < 0 || c.z < 0 || c.t < 0 || c.td < 0 && c.rh < 0 && c.q < 0) throw new Error("The table needs columns named pressure, height, temperature and dew point (or relative humidity, or mixing ratio), and the wind.");
    const data = lines.slice(head + 1).map(l => l.split(/\s*[,;]\s*/).map(x => x === "" ? NaN : +x)).filter(a => Number.isFinite(a[c.p]) && Number.isFinite(a[c.z]) && Number.isFinite(a[c.t])), k = c.s >= 0 && /kn|kt/.test(h[c.s]) ? .514444 : 1, warm = data[0]?.[c.t] > 150 ? 0 : 273.15, pa = data[0]?.[c.p] > 2000 ? 1 : 100, z0 = data[0]?.[c.z];
    for (const a of data) { const p = a[c.p] * pa, T = a[c.t] + warm, q = c.td >= 0 && Number.isFinite(a[c.td]) ? dew(a[c.td] + warm - 273.15, p) : c.rh >= 0 ? mix(a[c.rh] / 100 * esat(T), p) : a[c.q] / 1000, [u, v] = c.u >= 0 && c.v >= 0 ? [a[c.u], a[c.v]] : c.d >= 0 && c.s >= 0 ? wind(a[c.d], a[c.s] * k) : [0, 0]; add({ z: Math.max(2, a[c.z] - z0), p, T, q, u, v }); }
  } else if (wrf >= 0) {                                   // WRF ideal cases: pressure (hPa), theta (K), qv (g/kg); then height (m), theta, qv, u, v
    source = "input_sounding file"; const [ps, th0, q0] = nums[wrf], lev = nums.slice(wrf + 1).filter(a => a.length >= 5 && a.slice(0, 5).every(Number.isFinite)); let pi = Math.pow(ps / 1000, KAPPA), last = { z: 0, tv: th0 * (1 + .608 * q0 / 1000) };
    if (lev.length) add({ z: .5, p: ps * 100, T: th0 * pi, q: q0 / 1000, u: lev[0][3], v: lev[0][4] });
    for (const [z, th, q, u, v] of lev) { const tv = th * (1 + .608 * q / 1000); pi -= (z - last.z) * G / (CP * .5 * (tv + last.tv)); last = { z, tv }; if (pi <= .1) break; add({ z, p: 1e5 * Math.pow(pi, 1 / KAPPA), T: th * pi, q: q / 1000, u, v }); }
  } else {                                                 // PRES HGHT TEMP DWPT RELH MIXR DRCT SKNT
    const raw = nums.filter(a => a.length >= 8 && a.slice(0, 8).every(Number.isFinite) && a[0] <= 1100 && a[0] > 5), z0 = raw[0]?.[1];
    for (const [p, z, t, td, , , d, s] of raw) { const [u, v] = wind(d, s * .514444); if (!rows.length || z - z0 > rows.at(-1).z + 10) add({ z: rows.length ? z - z0 : 2, p: p * 100, T: t + 273.15, q: dew(td, p * 100), u, v }); }
  }
  if (!rows.length && !nums.some(a => a.length > 3 && a.every(Number.isFinite))) throw new Error("This is neither a weather file nor a sounding that the page knows");
  if (rows.length < 8) throw new Error("Need at least 8 rows of numbers with these columns: pressure (hPa), height (m), temperature (\u00b0C), dew point (\u00b0C), relative humidity, mixing ratio, wind direction (\u00b0), wind speed (knots)");
  if (rows.at(-1).z < 12000) throw new Error("The sounding must reach at least 12 km.");
  if (rows.some(r => r.T < 150 || r.T > 340 || r.q < 0 || r.q > .05 || Math.hypot(r.u, r.v) > 150)) throw new Error("Some values are impossible for air. Check the units and the order of the columns.");
  return { rows, elev: 0, source };
}
export const interp = (rows, z, f) => { if (z <= rows[0].z) return f(rows[0]); for (let i = 1; i < rows.length; i++) if (z <= rows[i].z) { const a = rows[i - 1], b = rows[i], t = (z - a.z) / (b.z - a.z); return f(a) * (1 - t) + f(b) * t; } return null; };
// values at the model's levels; above the last row the temperature is held constant
export function toLevels(rows, nz, lz) {
  const th = [], qv = [], u = [], v = [], top = rows.at(-1), t = r => r.T * Math.pow(1e5 / r.p, KAPPA);
  for (let k = 0; k < nz; k++) { const z = (k + .5) * lz / nz, in_ = interp(rows, z, t); th.push(in_ ?? t(top) * Math.exp(G * (z - top.z) / (CP * top.T))); qv.push(interp(rows, z, r => r.q) ?? top.q); u.push(interp(rows, z, r => r.u) ?? top.u); v.push(interp(rows, z, r => r.v) ?? top.v); }
  for (let k = 1; k < nz; k++) if (th[k] < th[k - 1]) th[k] = th[k - 1];                    // a sounding can be unstable by a hair; the model's background must not be
  return { th, qv, u, v };
}

/* ---------- the ingredients of a storm ---------- */
export function ingredients(rows) {
  const top = rows.at(-1).z, N = Math.floor(Math.min(top, 20000) / 100), a = f => Float64Array.from({ length: N }, (_, i) => interp(rows, i * 100 + 2, f)), p = a(r => Math.log(r.p)).map(Math.exp), T = a(r => r.T), q = a(r => r.q), u = a(r => r.u), v = a(r => r.v);
  let th = 0, qm = 0, n = 0; for (let i = 0; i < N && p[i] > p[0] - 1e4; i++) { const dp = p[i] - p[i + 1]; th += T[i] * Math.pow(1e5 / p[i], KAPPA) * dp; qm += q[i] * dp; n += dp; } th /= n; qm /= n;   // mixed over the lowest 100 hPa
  let Tp = th * Math.pow(p[0] / 1e5, KAPPA), lcl = null, lfc = null, el = null, cape = 0, cin = 0, neg = 0; const trace = [Tp], tv = (t, w) => t * (1 + .608 * w);
  for (let i = 1; i < N; i++) {
    let w = qm, t = trace[i - 1];
    for (let n = 0; n < 10; n++) {                          // dry until saturated, then the moist adiabat
      const dp = (p[i] - p[i - 1]) / 10, pp = p[i - 1] + dp * (n + .5), ws = mix(esat(t), pp);
      if (lcl === null && qm >= ws) lcl = Math.round((i - 1 + n / 10) * 100);
      t += (lcl === null ? KAPPA * t : (RD * t + LV * ws) / (CP + LV * LV * ws * .622 / (RD * t * t))) / pp * dp;
    }
    Tp = t; if (lcl !== null) w = mix(esat(Tp), p[i]);
    trace.push(Tp);
    const b = G * (tv(Tp, w) / tv(T[i], q[i]) - 1) * 100;
    if (b > 0 && lcl !== null) { if (lfc === null) { lfc = i * 100; cin = neg; } cape += b; el = i * 100; } else if (b < 0 && lfc === null) neg += b;
  }
  const at = z => Math.min(N - 1, Math.round(z / 100)), shear = Math.hypot(u[at(6000)] - u[0], v[at(6000)] - v[0]);
  let srh = 0; { let mu = 0, mv = 0; for (let i = 0; i <= at(6000); i++) { mu += u[i]; mv += v[i]; } mu /= at(6000) + 1; mv /= at(6000) + 1; const du = u[at(6000)] - u[at(300)], dv = v[at(6000)] - v[at(300)], m = Math.hypot(du, dv) || 1, cx = mu + 7.5 * dv / m, cy = mv - 7.5 * du / m; for (let i = 1; i <= at(3000); i++) srh += (u[i] - cx) * (v[i - 1] - cy) - (u[i - 1] - cx) * (v[i] - cy); }
  let zero = null, pw = 0; for (let i = 1; i < N; i++) { if (zero === null && T[i] < 273.15) zero = i * 100; pw += .5 * (q[i] + q[i - 1]) * (p[i - 1] - p[i]) / G; }
  return { cape, cin: lfc === null ? null : cin, lcl, lfc, el, shear, srh, zero, pw, trace, p, T, q };
}
export function plainWords(g) {
  const o = [];
  o.push(g.cape < 100 ? ["Fuel", "Almost none. Warm air that is pushed up will sink back, so expect little."] : g.cape < 1000 ? ["Fuel", "Some. Showers are possible."] : g.cape < 2500 ? ["Fuel", "Plenty for thunderstorms."] : ["Fuel", "Very much. Updrafts can be violent."]);
  if (g.cape >= 100) o.push((g.cin ?? 0) > -25 ? ["Lid", "Weak. Storms can start easily."] : g.cin > -100 ? ["Lid", "Moderate. The air needs a push to break through."] : ["Lid", "Strong. A storm may never start, even with fuel above."]);
  o.push(g.shear < 10 ? ["Wind change with height", "Small. Storms rain on themselves and die within an hour."] : g.shear < 20 ? ["Wind change with height", "Moderate. Storms can organise into groups."] : ["Wind change with height", "Large. A single storm can rotate, split and last for hours."]);
  return o;
}

/* ---------- map ---------- */
let rings = null;
export async function loadLand() { return rings ||= (await (await fetch(new URL("land.json", import.meta.url))).json()).rings; }
export function isLand(lat, lon) { let c = false; for (const r of rings || []) for (let i = 0, j = r.length - 2; i < r.length; j = i, i += 2) if (r[i + 1] > lat !== r[j + 1] > lat && lon < (r[j] - r[i]) * (lat - r[i + 1]) / (r[j + 1] - r[i + 1]) + r[i]) c = !c; return c; }
export class WorldMap {
  constructor(canvas, pick) {
    this.c = canvas; this.view = [-180, 180, 78]; this.pick = pick; let down = null;                     // west, east, middle is kept through lat centre
    this.lat0 = 10; canvas.addEventListener("pointerdown", e => { down = [e.clientX, e.clientY, 0]; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener("pointermove", e => { if (!down) return; const dx = e.clientX - down[0], dy = e.clientY - down[1]; if (Math.abs(dx) + Math.abs(dy) > 4 || down[2]) { down = [e.clientX, e.clientY, 1]; const k = this.span() / canvas.clientWidth; this.move(-dx * k, dy * k); } });
    canvas.addEventListener("pointerup", e => { if (down && !down[2]) { const r = canvas.getBoundingClientRect(), [lat, lon] = this.from(e.clientX - r.left, e.clientY - r.top); pick(lat, lon); } down = null; });
    canvas.addEventListener("pointercancel", () => down = null);
    new ResizeObserver(() => this.draw()).observe(canvas);
  }
  span() { return this.view[1] - this.view[0]; }
  half() { return .5 * this.span() * this.c.clientHeight / this.c.clientWidth; }
  move(a, b) { const s = this.span(); let w = this.view[0] + a; w = s >= 360 ? -180 : Math.max(-180, Math.min(180 - s, w)); this.view = [w, w + s]; const h = this.half(); this.lat0 = h >= 90 ? 0 : Math.max(-90 + h, Math.min(90 - h, this.lat0 + b)); this.draw(); }
  zoom(f, lat, lon) { const s = Math.max(12, Math.min(360, this.span() * f)), m = lon ?? .5 * (this.view[0] + this.view[1]); this.view = [m - s / 2, m + s / 2]; if (lat !== undefined) this.lat0 = lat; this.move(0, 0); }
  to(lat, lon) { const k = this.c.clientWidth / this.span(); return [(lon - this.view[0]) * k, this.c.clientHeight / 2 - (lat - this.lat0) * k]; }
  from(x, y) { const k = this.span() / this.c.clientWidth; return [Math.max(-85, Math.min(85, this.lat0 - (y - this.c.clientHeight / 2) * k)), Math.max(-180, Math.min(180, this.view[0] + x * k))]; }
  set(place, km, kmY = km, box = null) { this.place = place; this.km = km; this.kmY = kmY; this.box = box; this.draw(); }
  draw() {
    const c = this.c, d = Math.min(devicePixelRatio || 1, 2), W = c.clientWidth, H = c.clientHeight; if (!W || !rings) return; c.width = W * d; c.height = H * d; const g = c.getContext("2d"); g.scale(d, d);
    g.fillStyle = "#d5e0e1"; g.fillRect(0, 0, W, H); g.fillStyle = "#8fa396"; g.strokeStyle = "#50645a"; g.lineWidth = .8; g.beginPath();
    for (const r of rings) { let last = r[0], a = 1e9, b = -1e9; const u = []; for (let i = 0; i < r.length; i += 2) { last = r[i] - 360 * Math.round((r[i] - last) / 360); u.push(last); a = Math.min(a, last); b = Math.max(b, last); }   // shores that cross the date line stay in one piece
      for (const s of [-360, 0, 360]) if (b + s > this.view[0] && a + s < this.view[1]) { u.forEach((l, i) => { const [x, y] = this.to(r[2 * i + 1], l + s); i ? g.lineTo(x, y) : g.moveTo(x, y); }); g.closePath(); } }
    g.fill("evenodd"); g.stroke(); g.strokeStyle = "rgba(19,33,31,.22)"; g.beginPath(); const st = this.span() > 200 ? 30 : this.span() > 60 ? 10 : 5;
    for (let l = -180; l <= 180; l += st) { const [x] = this.to(0, l); g.moveTo(x, 0); g.lineTo(x, H); } for (let l = -90; l <= 90; l += st) { const [, y] = this.to(l, 0); g.moveTo(0, y); g.lineTo(W, y); } g.stroke();
    g.fillStyle = "#13211f"; g.font = "12px Archivo, sans-serif"; for (let l = -60; l <= 60; l += st) { const [, y] = this.to(l, 0); if (y > 12 && y < H - 4) { const t = l === 0 ? "Equator" : `${Math.abs(l)}\u00b0${l > 0 ? "N" : "S"}`; g.strokeStyle = "rgba(255,255,255,.75)"; g.lineWidth = 3; g.strokeText(t, 5, y - 3); g.fillText(t, 5, y - 3); } }
    if (this.box) { const b = this.box, [x0, y0] = this.to(b.north, b.west), [x1, y1] = this.to(b.south, b.east); g.strokeStyle = "#1d55b5"; g.lineWidth = 2; g.setLineDash([7, 5]); g.strokeRect(x0, y0, x1 - x0, y1 - y0); g.setLineDash([]); }   // what the visitor's files cover
    if (!this.place) return;
    const [x, y] = this.to(this.place.lat, this.place.lon), k = W / this.span(), h = this.kmY / 111.2 * k, w = this.km / 111.2 * k / Math.cos(this.place.lat * Math.PI / 180);
    g.strokeStyle = "#bd2f18"; g.lineWidth = 2.5; if (w > 5) g.strokeRect(x - w / 2, y - h / 2, w, h); g.beginPath(); g.arc(x, y, w > 24 ? 3 : 7, 0, 7); g.stroke(); g.fillStyle = "#bd2f18"; g.beginPath(); g.arc(x, y, 3, 0, 7); g.fill();
  }
}

/* ---------- starting files for the real WRF ---------- */
export function namelists({ lat, lon, day, hour, dx, nx, ny, hours, name, tech, title }) {
  const t0 = new Date(`${day}T${String(Math.floor(hour / 6) * 6).padStart(2, "0")}:00:00Z`), t1 = new Date(+t0 + Math.max(6, Math.ceil(hours / 6) * 6) * 36e5), iso = d => d.toISOString().slice(0, 19).replace("T", "_"), y = (d, f) => ({ y: d.getUTCFullYear(), m: d.getUTCMonth() + 1, d: d.getUTCDate(), h: d.getUTCHours() })[f], proj = Math.abs(lat) < 25 ? "mercator" : "lambert", dt = Math.max(1, Math.floor(6 * dx / 1000)), s = Math.sign(lat) || 1;
  const wps = `! Starting point written by NeuralWRF for: ${title}\n! Check every line against the WRF Users Guide before you use it.\n&share\n wrf_core = 'ARW',\n max_dom = 1,\n start_date = '${iso(t0)}',\n end_date   = '${iso(t1)}',\n interval_seconds = 21600,\n/\n\n&geogrid\n parent_id = 1,\n parent_grid_ratio = 1,\n i_parent_start = 1,\n j_parent_start = 1,\n e_we = ${nx + 1},\n e_sn = ${ny + 1},\n geog_data_res = 'default',\n dx = ${dx},\n dy = ${dx},\n map_proj = '${proj}',\n ref_lat = ${lat.toFixed(3)},\n ref_lon = ${lon.toFixed(3)},\n truelat1 = ${proj === "mercator" ? lat.toFixed(3) : (30 * s).toFixed(1)},\n truelat2 = ${(60 * s).toFixed(1)},\n stand_lon = ${lon.toFixed(3)},\n geog_data_path = 'SET_YOUR_GEOG_PATH',\n/\n\n&ungrib\n out_format = 'WPS',\n prefix = 'FILE',\n/\n\n&metgrid\n fg_name = 'FILE',\n/\n`;
  const input = `! Starting point written by NeuralWRF for: ${title}\n! Set num_metgrid_levels to match your input data. Check every line against the WRF Users Guide.\n&time_control\n start_year = ${y(t0, "y")}, start_month = ${y(t0, "m")}, start_day = ${y(t0, "d")}, start_hour = ${y(t0, "h")},\n end_year = ${y(t1, "y")}, end_month = ${y(t1, "m")}, end_day = ${y(t1, "d")}, end_hour = ${y(t1, "h")},\n interval_seconds = 21600,\n input_from_file = .true.,\n history_interval = ${dx >= 9000 ? 60 : 15},\n frames_per_outfile = 1000,\n restart = .false.,\n io_form_history = 2, io_form_restart = 2, io_form_input = 2, io_form_boundary = 2,\n/\n\n&domains\n time_step = ${dt},\n max_dom = 1,\n e_we = ${nx + 1}, e_sn = ${ny + 1}, e_vert = ${Math.max(45, tech.nz + 1)},\n p_top_requested = 5000,\n num_metgrid_levels = 34,\n num_metgrid_soil_levels = 4,\n dx = ${dx}, dy = ${dx},\n/\n\n&physics\n mp_physics = ${tech.ice ? 6 : 1},          ! ${tech.ice ? "WSM6, six kinds of water" : "Kessler warm rain"}\n cu_physics = ${dx > 10000 ? 1 : 0},          ! ${dx > 10000 ? "Kain-Fritsch, needed on a grid this coarse" : "none: the grid carries the storms itself"}\n ra_lw_physics = 4, ra_sw_physics = 4, radt = ${Math.max(5, Math.min(30, Math.round(dx / 1000)))},\n sf_sfclay_physics = 1, sf_surface_physics = 2, bl_pbl_physics = 1, bldt = 0,\n${name === "hurricane" ? ` isftcflx = 1,            ! drag and heat exchange for strong wind over sea\n sf_ocean_physics = ${tech.ocean ? 1 : 0},     ! ${tech.ocean ? "simple ocean mixed layer" : "fixed sea temperature"}\n${tech.ocean ? ` oml_hml0 = ${tech.oml}, oml_gamma = 0.14,\n` : ""}` : ""} num_soil_layers = 4,\n/\n\n&dynamics\n w_damping = 1,\n diff_opt = 1, km_opt = 4,\n damp_opt = 3, zdamp = 5000., dampcoef = 0.2,\n non_hydrostatic = .true.,\n moist_adv_opt = 1, scalar_adv_opt = 1,\n/\n\n&bdy_control\n spec_bdy_width = 5, specified = .true.,\n/\n\n&namelist_quilt\n nio_tasks_per_group = 0, nio_groups = 1,\n/\n${tech.elec ? "\n! Lightning: use WRF-ELEC with the NSSL microphysics; its extra options are in the WRF-ELEC documentation.\n" : ""}${tech.chem ? "\n! Smoke and ozone: build WRF-Chem and add a &chem section with emissions for this domain.\n" : ""}`;
  return { wps, input };
}
