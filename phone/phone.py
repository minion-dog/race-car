"""A page for a phone in the WiFi of the car: what the camera sees, the state, laps and lap times, and two buttons: START = the key G, STOP = SPACE.
Off until somebody presses P in the window. It runs in threads of the window's process, the driving process does not know about it: a slow phone only misses pictures.
It listens at one address only, that of this laptop in the car's WiFi, and only answers who knows the code at the end of the address. Nothing to install, no internet."""
import json
import secrets
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler
from socketserver import TCPServer, ThreadingMixIn

import cv2

PORT, MOST, SILENT_S = 8000, 16, 5.0                   # MOST = connections at the same time, SILENT_S = then a connection that says nothing is closed: garbage must not fill the laptop with threads
SIZE, QUALITY = (480, 270), 60                         # of a picture: about 15 kB, the car's camera needs the same WiFi
LETTERS = "abcdefghjkmnpqrstuvwxyz23456789"            # for the code, without those that look alike
NONE, GO, SPACE = 0xFF, ord("g"), ord(" ")             # keys as the window gets them, NONE = no key was pressed
FRESH_S, KEY_S = 3.0, 1.0                              # so old may the state be that a START was pressed at, and so long the window may take to obey it


def in_wifi_of(car):
    """The address of this laptop in the WiFi of the car, None = it is in another one. Nothing is sent for that."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(car)
            mine = s.getsockname()[0]
        except OSError:
            return None
    return mine if mine.split(".")[:2] == car[0].split(".")[:2] else None


class OneByOne:
    """The pipe to the driving process, when the window and the phone both give orders: it breaks if two threads write at the same moment."""

    def __init__(self, pipe):
        self.pipe, self.lock = pipe, threading.Lock()

    def send(self, order):
        with self.lock:
            self.pipe.send(order)


class Phone(threading.Thread):
    """The window calls show() and key() in every pass, both take no time. Everything else happens by itself."""

    def __init__(self, orders, car, stop_car):
        super().__init__(daemon=True)
        self.orders, self.car, self.stop_car = OneByOne(orders), car, stop_car
        self.code, self.text = "".join(secrets.choice(LETTERS) for _ in range(6)), "PHONE: one moment"
        self.picture, self.made, self.making = None, (None, None), threading.Lock()
        self.state = "STOPPED", 0.0, 0.0, [], ""
        self.waiting, self.until, self.t_stop, self.lock = NONE, 0.0, 0.0, threading.Lock()
        self.start()

    # what the window calls

    def show(self, shown, *state):
        """Only remembers: the work is done when a phone asks. state = word, seconds, laps, moments of the laps, text."""
        if shown is not None:
            self.picture = shown
        self.state = state

    def key(self, pressed):
        """The key for this pass of the window. The keyboard goes first, and its SPACE also wipes out a START that still waits here."""
        with self.lock:
            if pressed == NONE:
                pressed = self.waiting if time.perf_counter() < self.until else NONE
                self.waiting = NONE
            elif pressed == SPACE:
                self.waiting = NONE
        return pressed

    # what a phone asks for

    def halt(self):
        """STOP = SPACE. It goes to the driving process from here, because the window hangs while the mouse holds it. The window gets its key too, it has to end the recording."""
        with self.lock:
            self.waiting, self.until, self.t_stop = SPACE, float("inf"), time.perf_counter()
        try:
            self.orders.send(("stop",))
        except OSError:                                        # the driving process is gone
            self.stop_car()

    def go(self, seen):
        """START = G. Returns why not. seen = the moment of the state that this phone saw: a START that hung in the WiFi must not come after a STOP, or as a surprise."""
        with self.lock:
            now = time.perf_counter()
            if self.state[0] != "STOPPED":
                return "It is driving already"
            if self.picture is None:
                return "No picture from the car yet"
            if not max(self.t_stop, now - FRESH_S) < seen <= now:
                return "That came too late, press START again"
            self.waiting, self.until = GO, now + KEY_S
        return ""

    def now(self):
        """The state for the page. t comes back with a START."""
        word, seconds, laps, moments, text = self.state
        rounds = [b - a for a, b in zip(moments, moments[1:])]
        return {"state": word, "seconds": seconds, "laps": laps, "last": rounds[-1] if rounds else None, "best": min(rounds, default=None), "text": text, "t": time.perf_counter()}

    def jpeg(self):
        """The newest picture, made small in the thread of the phone that asks. Two phones share the work."""
        with self.making:
            picture = self.picture
            if picture is not self.made[0]:
                self.made = picture, cv2.imencode(".jpg", cv2.resize(picture, SIZE), [cv2.IMWRITE_JPEG_QUALITY, QUALITY])[1].tobytes()
            return self.made[1]

    # the server

    def run(self):
        """Opens the page as soon as the laptop is in the car's WiFi, and again when its address there has changed."""
        server = None
        while True:
            mine, text = in_wifi_of(self.car), self.text
            if server and server.server_address[0] != mine:
                server.server_close()
                server = None
            if server is None and mine:
                server = open_at(mine, self)
            self.text = "PHONE: http://%s:%d/%s" % (*server.server_address, self.code) if server else "PHONE: waits for the car's WiFi" if mine is None else "PHONE: not possible, no free port"
            if self.text != text:
                print(self.text, flush=True)
            if server:
                server.handle_request()                        # waits 1 s at most
            else:
                time.sleep(1.0)


def open_at(address, phone):
    for port in (PORT, 0):                                     # 0 = any free one, when another program has ours
        try:
            return Server((address, port), phone)
        except OSError:
            pass


class Server(ThreadingMixIn, TCPServer):
    """A thread for every request. Not the HTTPServer of Python: that one looks up the name of the laptop, which takes seconds in a WiFi without internet."""
    daemon_threads, timeout, request_queue_size = True, 1.0, MOST

    def __init__(self, address, phone):
        self.phone, self.open = phone, []
        super().__init__(address, Answer)

    def process_request(self, request, who):
        """Too many at once: the oldest has to go, not the newest. So a STOP always finds room, also between connections that say nothing."""
        self.open.append(request)
        if len(self.open) > MOST:
            try:
                socket.close(self.open.pop(0).detach())        # its thread ends at once, after a shutdown() it would still wait
            except OSError:                                    # it was just finished
                pass
        super().process_request(request, who)

    def shutdown_request(self, request):
        try:
            self.open.remove(request)
        except ValueError:                                     # it was the oldest
            pass
        super().shutdown_request(request)

    def handle_error(self, request, who):
        """A phone that is gone in the middle of a picture: nothing to do, its thread ends."""


class Answer(BaseHTTPRequestHandler):
    """One request, one connection (HTTP 1.0). Buttons are POST: a browser that only looks into the address can never start the car."""
    timeout, server_version, sys_version = SILENT_S, "RaceCar", ""

    def do_GET(self):
        what, phone = self.asked()[0], self.server.phone
        if what == "":
            self.answer(200, PAGE.encode(), "text/html; charset=utf-8")
        elif what == "now.json":
            self.answer(200, json.dumps(phone.now()).encode(), "application/json")
        elif what == "now.jpg" and phone.picture is not None:
            self.answer(200, phone.jpeg(), "image/jpeg")
        else:
            self.answer(404)

    def do_POST(self):
        what, more = self.asked()
        if what == "stop":
            self.server.phone.halt()
            self.answer(200, repr(time.perf_counter()).encode())       # a START that is pressed after this answer counts again
        elif what == "start":
            try:
                why_not = self.server.phone.go(float(more))
            except ValueError:
                why_not = "Not from this page"
            self.answer(409 if why_not else 200, why_not.encode())
        else:
            self.answer(404)

    def asked(self):
        """(what, what stands behind its question mark) of the address /code/what?more. Wrong code: (None, "")."""
        code, _, what = self.path[1:].partition("/")
        right = secrets.compare_digest(code.encode("utf-8", "replace"), self.server.phone.code.encode())
        return what.partition("?")[::2] if right else (None, "")

    def answer(self, status, body=b"", kind="text/plain; charset=utf-8", more=()):
        self.send_response(status)
        for name, value in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"), ("Referrer-Policy", "no-referrer"), *more):
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        """Nothing: the black window is for the car."""


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="color-scheme" content="light dark">
<title>Race Car</title>
<link rel="icon" href="data:,">
<style>
:root { --back: #f3f4f6; --card: #fff; --text: #14171c; --soft: #58606d; --warm: #8a5300; --race: #14713a; --bad: #b81d1d; }
@media (prefers-color-scheme: dark) { :root { --back: #0e1115; --card: #1b2027; --text: #f2f4f7; --soft: #a7b0bd; --warm: #ffc24d; --race: #62dc8d; --bad: #ff8a80; } }
* { box-sizing: border-box; margin: 0; }
body { display: flex; flex-direction: column; gap: 10px; height: 100vh; height: 100dvh; padding: 12px; padding-bottom: max(12px, env(safe-area-inset-bottom));
  background: var(--back); color: var(--text); font: 18px/1.3 system-ui, sans-serif; font-variant-numeric: tabular-nums; -webkit-user-select: none; user-select: none; touch-action: manipulation; }
#top { display: flex; justify-content: space-between; align-items: baseline; font-size: 32px; font-weight: 800; }
#top[data-state="WARM-UP"] { color: var(--warm); } #top[data-state="RACE"] { color: var(--race); } #top[data-state="NO CONTACT"] { color: var(--bad); }
#text { color: var(--soft); min-height: 1.3em; }
#picture { display: block; width: 100%; aspect-ratio: 16 / 9; border-radius: 10px; background: #000; object-fit: contain; }
#numbers { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
#numbers div { padding: 8px 4px; border-radius: 10px; background: var(--card); text-align: center; }
#numbers b { display: block; font-size: 30px; line-height: 1.15; } #numbers span { color: var(--soft); font-size: 16px; }
#word { min-height: 1.3em; font-weight: 700; text-align: center; } #word.bad { color: var(--bad); }
#buttons { flex: 1; margin-top: auto; display: grid; grid-template-columns: 2fr 3fr; gap: 12px; min-height: 110px; max-height: 260px; }
button { border: 0; border-radius: 16px; color: #fff; font: 800 34px system-ui, sans-serif; touch-action: manipulation; -webkit-tap-highlight-color: transparent; }
#start { background: #14713a; } #stop { background: #c41e1e; font-size: 48px; }
#start:disabled { background: var(--card); color: var(--soft); } button:active { filter: brightness(0.75); } button:focus-visible { outline: 4px solid var(--text); outline-offset: 2px; }
@media (orientation: landscape) { body { display: grid; grid-template: auto auto auto auto 1fr / 1.1fr 1fr; column-gap: 14px; } #picture { grid-area: 1 / 1 / -1 / 2; align-self: center; max-height: 100%; }
  #top, #text, #numbers, #word, #buttons { grid-column: 2; } #buttons { min-height: 90px; } }
</style>
</head>
<body>
<div id="top"><span id="state">CONNECTING</span><span id="seconds"></span></div>
<p id="text"></p>
<img id="picture" alt="">
<div id="numbers"><div><b id="laps">-</b><span>laps</span></div><div><b id="best">-</b><span>best lap</span></div><div><b id="last">-</b><span>last lap</span></div></div>
<p id="word" role="status"></p>
<div id="buttons"><button id="start" disabled>START</button><button id="stop">STOP</button></div>
<script>
"use strict";
const base = "/" + location.pathname.split("/")[1] + "/", $ = id => document.getElementById(id), wait = ms => new Promise(r => setTimeout(r, ms));
let t = 0;                                                     // the moment of the newest state, by the laptop's clock

async function ask(what, read = "text", method = "GET") {      // never hangs longer than 2 s
  const stop = new AbortController(), timer = setTimeout(() => stop.abort(), 2000);
  try {
    const r = await fetch(base + what, {method, cache: "no-store", signal: stop.signal});
    return [r.status, r.ok ? await r[read]() : await r.text()];
  } finally { clearTimeout(timer); }
}

function say(text, bad) { $("word").textContent = text; $("word").className = bad ? "bad" : ""; }

function show(q) {
  if ($("top").dataset.state != q.state) say("");
  $("top").dataset.state = $("state").textContent = q.state;
  $("seconds").textContent = q.state == "RACE" ? Math.ceil(q.seconds) + " s left" : q.state == "STOPPED" || q.seconds == null ? "" : Math.floor(q.seconds) + " s";
  $("text").textContent = q.text;
  $("start").disabled = q.state != "STOPPED";
  if (q.laps == null) return;                                  // no contact: the last numbers stay
  $("laps").textContent = q.laps.toFixed(1);
  for (const k of ["best", "last"]) $(k).textContent = q[k] == null ? "-" : q[k].toFixed(1) + " s";
}

async function look() {                                        // the state, then a picture, four times a second at most
  for (;; await wait(250)) {
    if (document.hidden) continue;                             // a phone in a pocket needs nothing from the WiFi
    try {
      const [status, q] = await ask("now.json", "json");
      if (status != 200) { show({state: "NO CONTACT", text: "This address is old. The new one is in the window on the laptop."}); continue; }
      t = Math.max(t, q.t); show(q);
      const [found, blob] = await ask("now.jpg", "blob");
      if (found == 200) {
        const old = $("picture").src;
        $("picture").src = URL.createObjectURL(blob);
        if (old) URL.revokeObjectURL(old);
      }
    } catch { show({state: "NO CONTACT", text: "The laptop does not answer. Is the phone in the car's WiFi?"}); }
  }
}

async function stop() {                                        // again until the laptop says yes
  say("STOP ...");
  for (let k = 0; k < 10; k++, await wait(150)) try {
    const [status, now] = await ask("stop", "text", "POST");
    if (status == 200) { t = Math.max(t, now); return say("STOP has arrived"); }
  } catch { }
  say("STOP DID NOT ARRIVE! Press SPACE on the laptop", true);
}

async function start() {                                       // only once: a START that comes late is a surprise
  let word = "START did not arrive";
  try { const [status, why] = await ask("start?" + t, "text", "POST"); word = status == 200 ? "" : why || word; } catch { }
  say(word, true);
}

$("stop").onpointerdown = $("stop").onclick = stop;            // already when the finger comes down. Twice does no harm
$("start").onclick = start;
look();
</script>
</body>
</html>
"""
