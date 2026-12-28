/* Keeps the whole page on the phone: once opened, it also runs without a network. It asks the network first, so a new version is shown at once.
   Without a network every address of a page shows the page, but a file that was never kept is missing. */

"use strict";

const NAME = "race-car-2";
const FILES = ["./", "index.html", "style.css", "car.js", "boards.js", "ghosts.js", "scene.js", "hands.js", "hud.js", "app.js", "qr.svg", "manifest.webmanifest", "icon-192.png", "icon-512.png"];

self.addEventListener("install", e => { self.skipWaiting(); e.waitUntil(caches.open(NAME).then(c => c.addAll(FILES))); });
self.addEventListener("activate", e => e.waitUntil(caches.keys().then(all => Promise.all(all.filter(q => q.startsWith("race-car-") && q !== NAME).map(q => caches.delete(q)))).then(() => self.clients.claim())));
self.addEventListener("fetch", e => {
  if (e.request.method !== "GET" || new URL(e.request.url).origin !== location.origin) return;
  e.respondWith(fetch(e.request).then(answer => {
    if (answer.ok) { const copy = answer.clone(); e.waitUntil(caches.open(NAME).then(c => c.put(e.request, copy))); }
    return answer;
  }).catch(() => caches.match(e.request, { ignoreSearch: true }).then(q => q || (e.request.mode === "navigate" ? caches.match("index.html") : Response.error()))));
});
