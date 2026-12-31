// Keeps a copy of the site so that it opens and runs without a connection. The network is asked first, so updates show at once.
const CACHE = "neuralwrf-5", FILES = ["./", "index.html", "model.html", "science.html", "download.html", "style.css", "site.js", "home.js", "page.js", "maps.js", "plan.js", "view3d.js", "world.js", "land.json", "LICENSE.txt", "archivo.woff2", "icon.svg", "manifest.webmanifest", "storm.json", "storm.bin", "img/icon-192.png",
  "engine/worker.js", "engine/cpu.js", "engine/gpu.js", "engine/check.js", "engine/volume.js", "engine/gpuphysics.js", "engine/reader.js", "engine/files.js", "engine/core.wasm", "engine/reference.json", "engine/reference.bin", "engine/weights.bin"];
self.addEventListener("install", e => e.waitUntil(caches.open(CACHE).then(c => c.addAll(FILES)).then(() => self.skipWaiting())));
self.addEventListener("activate", e => e.waitUntil(caches.keys().then(k => Promise.all(k.filter(n => n.startsWith("neuralwrf-") && n !== CACHE).map(n => caches.delete(n)))).then(() => self.clients.claim())));
self.addEventListener("fetch", e => {
  const u = new URL(e.request.url);
  if (e.request.method !== "GET" || u.origin !== location.origin || !u.href.startsWith(self.registration.scope) || u.pathname.endsWith(".zip")) return;
  e.respondWith(fetch(e.request).then(r => { if (r.ok) { const c = r.clone(); caches.open(CACHE).then(k => k.put(e.request, c)); } return r; }).catch(async () => (await caches.match(e.request, { ignoreSearch: true })) || (e.request.mode === "navigate" ? caches.match("./") : Response.error())));
});
