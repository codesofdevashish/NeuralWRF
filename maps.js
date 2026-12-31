// 2-D maps, line chart and NetCDF export.
const lerp = (stops, t) => { let i = 1; while (i < stops.length - 1 && t > stops[i][0]) i++; const [a, p] = stops[i - 1], [b, q] = stops[i], f = (t - a) / (b - a); return p.map((v, k) => v + f * (q[k] - v)); };
const MAPS = { diverging: [[0, [14, 52, 130]], [.25, [74, 134, 214]], [.47, [226, 235, 245]], [.5, [250, 250, 250]], [.53, [249, 230, 224]], [.75, [221, 100, 77]], [1, [122, 12, 24]]],
  rain: [[0, [250, 250, 250]], [.04, [214, 236, 214]], [.25, [104, 184, 120]], [.5, [38, 128, 160]], [.75, [30, 72, 150]], [1, [66, 20, 104]]] };
MAPS.range = [[0, [66, 20, 104]], [.25, [30, 72, 150]], [.5, [38, 128, 160]], [.75, [150, 205, 150]], [1, [250, 250, 240]]];
const LUT = Object.fromEntries(Object.entries(MAPS).map(([k, s]) => { const l = new Uint8ClampedArray(1024); for (let i = 0; i < 256; i++) l.set([...lerp(s, i / 255), 255], 4 * i); return [k, l]; }));
const PANELS = {
  supercell: [["w5", "Rising and sinking air at 5 km", "m/s", "diverging", "xy"], ["rain", "Rain so far", "mm", "rain", "xy"], ["w_xz", "Rising and sinking air, slice through the storm", "m/s", "diverging", "xz"], ["qr_xz", "Rain water, same slice", "g/kg", "rain", "xz"]],
  place: [["w5", "Rising and sinking air at 5 km", "m/s", "diverging", "xy"], ["rain", "Rain so far", "mm", "rain", "xy"], ["w_xz", "Rising and sinking air, slice through the storm", "m/s", "diverging", "xz"], ["ice_xz", "Ice, snow and graupel, same slice", "g/kg", "rain", "xz"], ["cold", "Temperature change near the ground", "K", "diverging", "xy"], ["ground", "Temperature of the ground or sea", "\u00b0C", "range", "xy"]],
  lightning: [["flash", "Where lightning started, flashes per grid cell", "", "rain", "xy"], ["rain", "Rain so far", "mm", "rain", "xy"], ["charge_xz", "Electric charge, slice through the storm", "nC/m\u00b3", "diverging", "xz"], ["ice_xz", "Ice, snow and graupel, same slice", "g/kg", "rain", "xz"], ["w_xz", "Rising and sinking air, same slice", "m/s", "diverging", "xz"], ["qr_xz", "Rain water, same slice", "g/kg", "rain", "xz"]],
  air: [["smoke", "Smoke above each square metre", "mg/m\u00b2", "rain", "xy"], ["no2", "NO2 above each square metre", "\u00b5mol/m\u00b2", "rain", "xy"], ["smoke_xz", "Smoke by height, average across the area", "\u00b5g/m\u00b3", "rain", "xz"], ["o3_xz", "Ozone, slice through the storm", "ppb", "range", "xz"], ["rain", "Rain so far", "mm", "rain", "xy"], ["flash", "Where lightning started, flashes per grid cell", "", "rain", "xy"]],
  hurricane: [["wind", "Wind 10 m above the sea", "m/s", "rain", "xy"], ["ps", "Pressure at the sea surface", "hPa", "range", "xy"], ["wind_xz", "Wind, slice through the centre", "m/s", "rain", "xz"], ["warm_xz", "Warmer or colder than the surroundings, same slice", "K", "diverging", "xz"], ["rain", "Rain so far", "mm", "rain", "xy"], ["sst", "Change of the sea temperature", "K", "diverging", "xy"]],
  data: [["rain", "Rain so far", "mm", "rain", "xy"], ["w5", "Rising and sinking air at 5 km", "m/s", "diverging", "xy"], ["w_xz", "Rising and sinking air, slice through the strongest updraft", "m/s", "diverging", "xz"], ["ice_xz", "Ice, snow and graupel, same slice", "g/kg", "rain", "xz"], ["cold", "Potential temperature near the ground, compared with the average at the start", "K", "diverging", "xy"], ["ground", "Temperature of the ground or sea", "\u00b0C", "range", "xy"]],
  dataWide: [["wind", "Wind 10 m above the surface", "m/s", "rain", "xy"], ["ps", "Pressure at the surface", "hPa", "range", "xy"], ["rain", "Rain so far", "mm", "rain", "xy"], ["ground", "Temperature of the ground or sea", "\u00b0C", "range", "xy"], ["wind_xz", "Wind, slice through the lowest pressure", "m/s", "rain", "xz"], ["warm_xz", "Warmer or colder than the average at the start, same slice", "K", "diverging", "xz"]],
  outflow: [["theta", "Temperature change (potential)", "K", "diverging", "xz"], ["w", "Rising and sinking air", "m/s", "diverging", "xz"]] };
const short = v => Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(1) : v === 0 ? "0" : v.toPrecision(2);
const nice = (a, b, n) => { const raw = (b - a) / n, m = 10 ** Math.floor(Math.log10(raw)), s = [1, 2, 2.5, 5, 10].map(k => k * m).find(k => k >= raw), o = []; for (let v = Math.ceil(a / s - 1e-9) * s; v <= b + 1e-9 * s; v += s) o.push(+v.toPrecision(10)); return o; };
const el = (t, c, s) => { const e = document.createElement(t); if (c) e.className = c; if (s !== undefined) e.textContent = s; return e; };

export function makeMaps(box, name, cfg) {
  box.replaceChildren(); box.classList.toggle("one", name === "outflow");
  const X = cfg.lx / 1e3, Y = cfg.ly / 1e3, Z = cfg.lz / 1e3, items = PANELS[name === "data" && cfg.wide ? "dataWide" : name].map(([key, title, unit, cmap, pl]) => {
    const fig = el("figure"), cap = el("figcaption", "", title), read = el("span"), plot = el("div", "plot"), cv = el("canvas"), sc = el("div", "scale"), lo = el("span"), bar = el("canvas"), hi = el("span"), top = pl === "xy" ? Y : Z;
    cv.width = 1000; cv.height = Math.round(1000 * (pl === "xy" ? Y / X : name === "outflow" ? .24 : .5)); cv.setAttribute("role", "img"); cv.setAttribute("aria-label", title);
    bar.width = 256; bar.height = 1; const g = bar.getContext("2d"), im = g.createImageData(256, 1); im.data.set(LUT[cmap]); g.putImageData(im, 0, 0);
    const ax = (t, css) => { const s = el("span", "ax", t); s.style.cssText = css; plot.append(s); };
    plot.append(cv); cap.append(read); sc.append(lo, bar, hi); fig.append(cap, plot, sc); box.append(fig);
    for (const x of nice(0, X, 4)) ax(x, `left:calc(48px + (100% - 48px)*${x / X});bottom:20px;transform:translateX(-50%)`);
    for (const y of nice(0, top, 4)) ax(y, `right:calc(100% - 42px);bottom:calc(40px + (100% - 40px)*${y / top});transform:translateY(50%)`);
    ax("km", "left:calc(48px + (100% - 48px)/2);bottom:0;transform:translateX(-50%)"); ax(pl === "xy" ? "km" : "height, km", "left:0;top:calc((100% - 40px)/2);transform:translate(-50%,-50%) rotate(-90deg) translateY(8px)");
    const it = { key, unit, cmap, cv, lo, hi, small: el("canvas"), now: null };
    cv.onpointermove = e => { if (!it.now) return; const r = cv.getBoundingClientRect(), u = (e.clientX - r.left) / r.width, w = 1 - (e.clientY - r.top) / r.height, p = it.now, i = Math.min(p.nx - 1, Math.max(0, Math.floor(u * p.nx))), j = Math.min(p.ny - 1, Math.max(0, Math.floor(w * p.ny))); read.textContent = `${short(p.v[j * p.nx + i])} ${unit} at ${(u * X).toFixed(0)} km, ${pl === "xy" ? (w * top).toFixed(0) : (w * top).toFixed(1)} km${pl === "xy" ? "" : " high"}`; };
    cv.onpointerleave = () => read.textContent = "";
    return it;
  });
  return (slices, ranges) => { for (const it of items) paint(it, slices[it.key], ranges[it.key]); };
}
function paint(it, p, r) {
  const m = Math.max(Math.abs(r[0]), Math.abs(r[1]), 1e-3), lo = it.cmap === "diverging" ? -m : it.cmap === "range" ? r[0] : 0, hi = it.cmap === "diverging" ? m : it.cmap === "range" ? Math.max(r[1], r[0] + .1) : Math.max(r[1], 1e-3), L = LUT[it.cmap], s = it.small;
  s.width = p.nx; s.height = p.ny; it.now = p;
  const c = s.getContext("2d"), im = c.createImageData(p.nx, p.ny), k = 255 / (hi - lo);
  for (let j = 0; j < p.ny; j++) for (let i = 0; i < p.nx; i++) { const q = 4 * Math.max(0, Math.min(255, Math.round((p.v[j * p.nx + i] - lo) * k))), o = 4 * ((p.ny - 1 - j) * p.nx + i); im.data[o] = L[q]; im.data[o + 1] = L[q + 1]; im.data[o + 2] = L[q + 2]; im.data[o + 3] = 255; }
  c.putImageData(im, 0, 0);
  const g = it.cv.getContext("2d"); g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high"; g.drawImage(s, 0, 0, it.cv.width, it.cv.height);
  it.lo.textContent = short(lo); it.hi.textContent = `${short(hi)} ${it.unit}`;
}

export function line(series, xname, yname) {
  const W = Math.min(1100, Math.max(340, innerWidth - 40)), H = 240, l = 52, r = 12, t = 12, b = 42, xs = series.flatMap(s => s.x), ys = series.flatMap(s => s.y), x0 = Math.min(...xs), x1 = Math.max(...xs, x0 + 1e-9), free = series.some(s => s.free), y0 = free ? Math.floor(Math.min(...ys) / 5) * 5 : Math.min(0, ...ys), y1 = free ? Math.ceil(Math.max(...ys) / 5) * 5 + .01 : Math.max(...ys, y0 + 1e-9) * 1.06;
  const X = v => l + (W - l - r) * (v - x0) / (x1 - x0), Y = v => H - b - (H - b - t) * (v - y0) / (y1 - y0);
  return `<svg class="line" viewBox="0 0 ${W} ${H}" role="img" aria-label="${yname} against ${xname}">${nice(y0, y1, 4).map(v => `<path d="M${l} ${Y(v)}H${W - r}" stroke="rgba(19,33,31,.18)"/><text x="${l - 8}" y="${Y(v) + 4}" text-anchor="end">${v}</text>`).join("")}${nice(x0, x1, W < 600 ? 4 : 8).map(v => `<text x="${X(v)}" y="${H - b + 18}" text-anchor="middle">${v}</text>`).join("")}<text x="${(W + l) / 2}" y="${H - 5}" text-anchor="middle">${xname}</text><text transform="translate(14 ${(H - b) / 2}) rotate(-90)" text-anchor="middle">${yname}</text>${series.map(s => `<path d="${s.x.map((v, i) => `${i ? "L" : "M"}${X(v).toFixed(1)} ${Y(s.y[i]).toFixed(1)}`).join("")}" fill="none" stroke="${s.c}" stroke-width="2.5" stroke-linejoin="round"${s.dash ? ` stroke-dasharray="${s.dash}"` : ""}/>`).join("")}</svg><p class="soft">${series.map(s => `<svg width="30" height="8" aria-hidden="true"><path d="M0 4H26" stroke="${s.c}" stroke-width="3"${s.dash ? ` stroke-dasharray="${s.dash}"` : ""}/></svg> ${s.n}`).join("&emsp;")}</p>`;
}

/* The model state as a classic NetCDF file (CDF-2), readable by xarray, ncview, Panoply and MATLAB. */
export function netcdf({ cfg, time, fields: f, base, layout: lay, data, t0 }, title) {
  const { nx, ny, nz, lx, ly, lz, kind } = cfg, L = nx * ny, dx = lx / nx, dy = ly / ny, dz = lz / nz, dims = { z: nz, zw: nz + 1, y: ny, yv: ny, x: nx, xu: nx };
  const rho = Float32Array.from({ length: L * nz }, (_, c) => base[1][Math.floor(c / L)] + f.rho[c]), left = (c, a) => a === "x" ? (c % nx ? c - 1 : c + nx - 1) : (Math.floor(c / nx) % ny ? c - nx : c + L - nx);
  const over = (src, fn) => src.slice(0, L * nz).map((v, c) => v / fn(c)), ax = (n, o, d) => Float32Array.from({ length: n }, (_, i) => (i + o) * d);
  const thm = Float32Array.from({ length: L * nz }, (_, c) => { const k = Math.floor(c / L); return base[2][k] + (f.T[c] - base[2][k] * f.rho[c]) / rho[c]; });
  const vars = [["x", ["x"], "m", "cell centre", ax(nx, .5, dx)], ["xu", ["xu"], "m", "west cell face", ax(nx, 0, dx)], ["y", ["y"], "m", "cell centre", ax(ny, .5, dy)], ["yv", ["yv"], "m", "south cell face", ax(ny, 0, dy)], ["z", ["z"], "m", "height of cell centre", ax(nz, .5, dz)], ["zw", ["zw"], "m", "height of cell interface", ax(nz + 1, 0, dz)],
    ["rho_d", ["z", "y", "x"], "kg m-3", "dry air density", rho], ["u", ["z", "y", "xu"], "m s-1", `x wind, relative to a grid that moves at ${kind === 2 ? cfg.par.GU : kind ? 15 : 0} m/s`, over(f.U, c => .5 * (rho[c] + rho[left(c, "x")]))], ["v", ["z", "yv", "x"], "m s-1", kind === 2 ? `y wind, relative to a grid that moves at ${cfg.par.GV} m/s` : "y wind", over(f.V, c => .5 * (rho[c] + rho[left(c, "y")]))],
    ["w", ["zw", "y", "x"], "m s-1", "vertical wind", f.W.map((v, c) => c < L || c >= L * nz ? 0 : v / (.5 * (rho[c] + rho[c - L])))]];
  if (kind) { const q = n => over(f[n], c => rho[c]), qv = q("qv"); vars.push(["theta", ["z", "y", "x"], "K", "potential temperature", thm.map((v, c) => v / (1 + 461.6 / 287 * qv[c]))], ["qv", ["z", "y", "x"], "kg kg-1", "water vapour mixing ratio", qv], ["qc", ["z", "y", "x"], "kg kg-1", "cloud water mixing ratio", q("qc")], ["qr", ["z", "y", "x"], "kg kg-1", "rain water mixing ratio", q("qr")], ["rain_accum", ["y", "x"], "kg m-2", "rain at the ground since the start", f.rain]); }
  if (kind === 2) {
    const q = n => over(f[n], c => rho[c]), v3 = (n, u, l, d) => vars.push([n, ["z", "y", "x"], u, l, d]), v2 = (n, u, l, d) => vars.push([n, ["y", "x"], u, l, d]);
    if (f.qi) { v3("qi", "kg kg-1", "cloud ice mixing ratio", q("qi")); v3("qs", "kg kg-1", "snow mixing ratio", q("qs")); v3("qg", "kg kg-1", "graupel mixing ratio", q("qg")); }
    if (lay.elec) ["cloud and ions", "rain", "ice", "snow", "graupel"].forEach((w, n) => v3("charge_" + w.split(" ")[0], "C m-3", "electric charge on " + w, f[`q${lay.elec + n}`]));
    if (lay.elec) v2("flashes", "1", "lightning flashes started in this cell since the start", f.flash);
    if (lay.chem) [["smoke", "kg m-3", "smoke"], ["no", "mol m-3", "nitric oxide"], ["no2", "mol m-3", "nitrogen dioxide"], ["o3", "mol m-3", "ozone"], ["hno3", "mol m-3", "nitric acid"]].forEach(([n, u, l], i) => v3(n, u, l, f[`q${lay.chem + i}`]));
    v2("ps", "Pa", "surface pressure", f.ps); v2("tsfc", "K", "ground or sea surface temperature", f.tsfc);
  }
  if (!kind) vars.push(["theta", ["z", "y", "x"], "K", "potential temperature", thm]);
  return write(dims, vars, [["Conventions", "CF-1.11"], ["title", title], ["source", "NeuralWRF, browser version"], ["history", new Date().toISOString() + " written by the web page"], ["simulated_time_s", time], ["time_step_s", cfg.dt], ...(t0 ? [["start_time", new Date(t0).toISOString()], ["centre_latitude", cfg.par.LAT], ["centre_longitude", data.spec.lon0]] : []), ["comment", `Idealised simulation, not a forecast. Flat ground${cfg.source ? "" : ", one starting profile"}.`]]);
}
/* everything needed to go on with a run later, bit for bit, on the same kind of processor */
export function restartFile({ cfg, steps, every, time, fields: f, data, t0 }, title, name) {
  const { nx, ny, nz } = cfg, map = k => ["rain", "tsfc", "flash", "ps", "sun", "oml", "qgnd", "pblh", "dep", "icefall", "hu", "hv", "wst", "oq"].includes(k), d3 = Object.keys(f).filter(k => !map(k)), d2 = Object.keys(f).filter(map);
  return write({ z: nz, zw: nz + 1, y: ny, x: nx }, [...d3.map(k => ["raw_" + k, [k === "W" ? "zw" : "z", "y", "x"], "", "model variable " + k, f[k]]), ...d2.map(k => ["map_" + k, ["y", "x"], "", "surface variable " + k, f[k]])],
    [["title", `${title}, saved to be continued`], ["simulated_time_s", time], ["neuralwrf_config", JSON.stringify({ version: 1, name, title, cfg, steps, every, data, t0, fields: d3, maps: d2 })]]);
}
function write(dims, vars, attrs) {
  const enc = new TextEncoder();
  const b = [], i32 = v => b.push(v >>> 24 & 255, v >>> 16 & 255, v >>> 8 & 255, v & 255), str = s => { const e = enc.encode(s); i32(e.length); for (const c of e) b.push(c); while (b.length % 4) b.push(0); }, att = a => { i32(a.length ? 12 : 0); i32(a.length); for (const [n, v] of a) { str(n); if (typeof v === "string") { i32(2); str(v); } else { i32(5); i32(1); const d = new DataView(new ArrayBuffer(4)); d.setFloat32(0, v); i32(d.getUint32(0)); } } };
  const header = off => { b.length = 0; b.push(67, 68, 70, 2); i32(0); const dn = Object.keys(dims); i32(10); i32(dn.length); for (const n of dn) { str(n); i32(dims[n]); }
    att(attrs);
    i32(11); i32(vars.length); let o = off; for (const [n, d, u, ln, v] of vars) { str(n); i32(d.length); d.forEach(x => i32(dn.indexOf(x))); att([["units", u], ["long_name", ln]]); i32(5); i32(v.length * 4); i32(Math.floor(o / 2 ** 32)); i32(o % 2 ** 32); o += v.length * 4; } return b.length; };
  const h = header(0); header(h);
  const parts = [Uint8Array.from(b)];
  for (const v of vars) { const a = v[4], d = new DataView(new ArrayBuffer(a.length * 4)); for (let i = 0; i < a.length; i++) d.setFloat32(4 * i, a[i]); parts.push(d.buffer); }
  return new Blob(parts, { type: "application/x-netcdf" });
}
