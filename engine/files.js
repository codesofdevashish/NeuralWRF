// Opens the visitor's own files, in the browser: classic NetCDF (1, 2, 5) by itself, NetCDF-4 / HDF5 through h5wasm, loaded only when needed.
// Every file becomes { attrs, vars: { name: { shape, attrs, dims, read(start, count) } } }; nothing leaves the computer.
const TYPES = { 1: [1, "getInt8"], 2: [1, null], 3: [2, "getInt16"], 4: [4, "getInt32"], 5: [4, "getFloat32"], 6: [8, "getFloat64"], 7: [1, "getUint8"], 8: [2, "getUint16"], 9: [4, "getUint32"], 10: [8, "getBigInt64"], 11: [8, "getBigUint64"] };

async function classic(blob, version) {
  let buf = new DataView(await blob.slice(0, Math.min(blob.size, 2 ** 20)).arrayBuffer()), p = 4; const big = version === 5, dec = new TextDecoder();
  const need = async n => { if (p + n > buf.byteLength && buf.byteLength < blob.size) buf = new DataView(await blob.slice(0, Math.min(blob.size, Math.max(4 * buf.byteLength, p + n))).arrayBuffer()); if (p + n > buf.byteLength) throw new Error("the file ends too early"); };
  const i32 = async () => { await need(4); p += 4; return buf.getUint32(p - 4); }, i64 = async () => { await need(8); p += 8; return Number(buf.getBigUint64(p - 8)); }, len = big ? i64 : i32;
  const name = async () => { const n = await len(); await need(n + 3); const s = dec.decode(new Uint8Array(buf.buffer, p, n)); p += n + 3 & ~3; return s; };
  const atts = async () => { const o = {}; await i32(); for (let n = await len(); n > 0; n--) { const k = await name(), t = await i32(), c = await len(), [w, g] = TYPES[t] || [0]; if (!w) throw new Error("unknown data type"); await need(w * c + 3); if (t === 2) o[k] = dec.decode(new Uint8Array(buf.buffer, p, c)).replace(/\0+$/, ""); else { const v = Array.from({ length: c }, (_, i) => Number(buf[g](p + i * w))); o[k] = c === 1 ? v[0] : v; } p += w * c + 3 & ~3; } return o; };
  let recs = await len(); const dims = []; await i32(); for (let n = await len(); n > 0; n--) dims.push([await name(), await len()]);
  const attrs = await atts(), list = []; await i32();
  for (let n = await len(); n > 0; n--) { const v = { name: await name() }; v.ids = []; for (let d = await len(); d > 0; d--) v.ids.push(await len()); v.attrs = await atts(); v.type = await i32(); v.size = await len(); v.begin = version === 1 ? await i32() : await i64(); v.rec = v.ids.length > 0 && dims[v.ids[0]][1] === 0; list.push(v); }
  const recvars = list.filter(v => v.rec), pad = v => { const b = TYPES[v.type][0] * v.ids.slice(1).reduce((a, d) => a * dims[d][1], 1); return recvars.length === 1 ? b : b + 3 & ~3; }, step = recvars.reduce((a, v) => a + pad(v), 0);
  if (recvars.length && (recs === 0xffffffff || recs > 1e9)) recs = Math.floor((blob.size - Math.min(...recvars.map(v => v.begin))) / step);
  const vars = {};
  for (const v of list) {
    const shape = v.ids.map((d, i) => i === 0 && v.rec ? recs : dims[d][1]), [w, g] = TYPES[v.type];
    vars[v.name] = { shape, attrs: v.attrs, dims: v.ids.map(d => dims[d][0]), text: v.type === 2, async read(start = shape.map(() => 0), count = shape.map((n, i) => n - start[i])) {
      const N = count.reduce((a, b) => a * b, 1), out = new (v.type === 6 || v.type >= 10 ? Float64Array : Float32Array)(N), nd = shape.length;
      let run = nd ? count[nd - 1] : 1, inner = nd - 1; while (inner > (v.rec ? 1 : 0) && start[inner] === 0 && count[inner] === shape[inner]) { inner--; run *= count[inner]; }   // read whole runs at once
      if (nd === 0) inner = -1; const idx = start.slice(0, Math.max(inner, 0)), strides = Array(nd).fill(1); for (let i = nd - 2; i >= 0; i--) strides[i] = strides[i + 1] * shape[i + 1];
      for (let o = 0; o < N; o += run) {
        let at = v.begin; for (let i = 0; i < nd; i++) { const x = i < inner ? idx[i] : start[i]; at += v.rec && i === 0 ? x * step : x * strides[i] * w; }
        const d = new DataView(await blob.slice(at, at + run * w).arrayBuffer()); if (d.byteLength < run * w) throw new Error("the file is cut short");
        for (let i = 0; i < run; i++) out[o + i] = v.type === 2 ? d.getUint8(i) : Number(d[g](i * w));
        for (let i = inner - 1; i >= 0; i--) { if (++idx[i] < start[i] + count[i]) break; idx[i] = start[i]; }
      }
      return out; } };
  }
  return { attrs, vars };
}

let h5 = null, serial = 0;
async function modern(blob) {
  h5 ||= await import("../vendor/h5wasm/hdf5_hl.js"); const m = await h5.ready, FS = m.FS, dir = `/f${serial++}`; let path = `${dir}.h5`;
  try { FS.mkdir(dir); FS.mount(m.WORKERFS || FS.filesystems.WORKERFS, { blobs: [{ name: "a", data: blob }] }, dir); path = `${dir}/a`; }   // reads pieces of a large file as they are needed
  catch { if (blob.size > 1.5 * 2 ** 30) throw new Error("the file is too large for this browser; cut out the area and times you need first"); FS.writeFile(path, new Uint8Array(await blob.arrayBuffer())); }
  let f; try { f = new h5.File(path, "r"); f.keys(); } catch { throw new Error("the file is damaged or was cut short"); }
  const num = v => typeof v === "bigint" ? Number(v) : ArrayBuffer.isView(v) ? v.length === 1 ? Number(v[0]) : Array.from(v, Number) : v, att = o => Object.fromEntries(Object.keys(o.attrs).filter(k => !/^(DIMENSION_LIST|REFERENCE_LIST|_Netcdf4|CLASS|NAME)/.test(k)).map(k => { try { return [k, num(o.attrs[k].value)]; } catch { return [k, null]; } }));
  const vars = {};
  for (const k of f.keys()) { const d = f.get(k); if (!d?.shape || typeof d.slice !== "function") continue; const shape = d.shape.map(Number); vars[k] = { shape, attrs: att(d), dims: null, text: typeof d.dtype === "string" && d.dtype.startsWith("S"), async read(start = shape.map(() => 0), count = shape.map((n, i) => n - start[i])) { const v = shape.length ? d.slice(start.map((s, i) => [s, s + count[i]])) : [d.value]; if (this.text || typeof v === "string" || typeof v?.[0] === "string") return typeof v === "string" ? [v] : v; const a = ArrayBuffer.isView(v) ? v : [v]; return a instanceof Float32Array || a instanceof Float64Array ? a : Float64Array.from(a, Number); } }; }
  return { attrs: att(f), vars };
}

export async function openFile(blob) {
  const m = new Uint8Array(await blob.slice(0, 8).arrayBuffer()), s = String.fromCharCode(...m);
  if (s.startsWith("CDF") && [1, 2, 5].includes(m[3])) return classic(blob, m[3]);
  if (s.slice(1, 4) === "HDF") return modern(blob);
  if (s.startsWith("GRIB")) throw new Error("GRIB files cannot be read here. Convert them first, for example: cdo -f nc copy in.grib out.nc");
  return null;                                             // perhaps text: a sounding
}
// values with packing undone and missing values as NaN
export async function values(v, start, count) {
  const a = await v.read(start, count), { scale_factor: s = 1, add_offset: o = 0, _FillValue: f, missing_value: m } = v.attrs, out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = a[i] === f || a[i] === m || !(Math.abs(a[i]) < 1e30) ? NaN : a[i] * s + o;
  return out;
}
