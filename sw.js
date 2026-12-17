// Offline cache: app shell plus the recognition library and model (cache first).
const CACHE = 'lippen-tastatur-v0.1.0';
const SHELL = ['./', 'index.html', 'style.css', 'app.js', 'lip.js', 'startliste.js', 'manifest.webmanifest', 'icon.svg', 'icon-192.png', 'icon-512.png'];
self.addEventListener('install', e => e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL)).then(() => self.skipWaiting())));
self.addEventListener('activate', e => e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim())));
self.addEventListener('fetch', e => {
  const u = new URL(e.request.url);
  if (e.request.method !== 'GET') return;
  const external = u.origin !== location.origin;
  if (external && !/cdn\.jsdelivr\.net|storage\.googleapis\.com/.test(u.host)) return;
  // own files: network first so updates arrive; library and model: cache first
  e.respondWith(external
    ? caches.match(e.request).then(r => r || fetch(e.request).then(res => { if (res.ok) { const cl = res.clone(); caches.open(CACHE).then(c => c.put(e.request, cl)); } return res; }))
    : fetch(e.request).then(res => { if (res.ok) { const cl = res.clone(); caches.open(CACHE).then(c => c.put(e.request, cl)); } return res; }).catch(() => caches.match(e.request)));
});
