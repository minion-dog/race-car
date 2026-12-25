"""Race app (laptop): drives the FPV car over WiFi and shows what it thinks.

v6 (20 Dec 2026, evening): when it races (G) the car is driven by the new pilot in pilot.py (must sit next
to this file): new eyes (edge lines / centre dashes / end of the board), real speed and turning measured from
the picture, a short memory of lines beside the car, and many tried-out futures per frame. The old line
finder further down is no longer used for driving.

Screen: live video + the found centre line + the steering target, steering in DEGREES,
throttle in %, estimated speed in cm/s, the state, frame age (delay) and loop time.

States
  IDLE     nothing is sent but STOP
  MANUAL   you drive with the keyboard (W/S throttle, A/D steer, SPACE stop) - also records laps
  AUTO     follows the centre line by itself (simple version; the full race driver plugs in here)
  RECOVER  AUTO lost the line: slow down, keep the last steering fading out, look for the line
  STOP     safety stop (video stopped / line lost too long / you pressed X)

Safety (from the Gemini idea list, 17 Dec)
  watchdog   no new video frame for 0.3 s -> throttle off at once (STOP); comes back by itself
  launch     throttle ramps up over 0.4 s from a standstill (no wheel spin)
  telemetry  every loop goes to a CSV: time, frame, wheel %, speed %, steering deg, state, delays

Test mode (T): runs one check at a time and shows the result on screen; nothing else runs.
  1 video      frame rate, frame age, biggest gap
  2 steering   wheels sweep left -> centre -> right (car must be lifted or on a stand!)
  3 throttle   0.5 s at the test throttle, then coast (needs 1 m of floor)
  4 watchdog   pretends the video stopped: the car must stop by itself
  5 line       shows the found centre line live, car does not move
  6 streams    tries other video streams of the camera (a smaller one may have less delay)
  7 cmd rate   switches commands between 20 and 50 per second (does the car react faster?)
Keys: T test menu (1-5 inside), M manual, G go (auto), I idle, X stop, R record on/off, Q quit.
Run without the car:  race_app.py --video some_fpv.mp4   (commands are only shown, not sent)
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import select
import socket
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS",
                      "rtsp_transport;udp|fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

# ---- lane finder (racer/perception.py, inlined) ----
"""Lane finder for the car's FPV picture.

The road on the class mat is dark grey with a white dashed centre line and white edge lines.
From the bottom of the picture upward we follow the dark road region the car stands on, take
the middle of it in every row, and turn those image points into floor points (cm, x ahead,
y left) with the flat-floor camera model. Works on a 640x360 copy of the frame.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Camera:
    """Pinhole numbers at 640x360 (bnaya team measured f=305 px, horizon row 199, height 3 cm).
    The real values are calibrated from the car; these are the starting guesses."""
    w: int = 640
    h: int = 360
    f: float = 305.0
    cx: float = 320.0
    horizon: float = 199.0
    height_cm: float = 3.0

    def scaled(self, k: float) -> "Camera":
        """The same camera at k times the size (k=0.5 -> 320x180)."""
        return Camera(int(round(self.w * k)), int(round(self.h * k)), self.f * k, self.cx * k,
                      self.horizon * k, self.height_cm)

    def to_floor(self, u: np.ndarray, v: np.ndarray):
        dv = np.maximum(v - self.horizon, 1e-3)
        x = self.height_cm * self.f / dv            # ahead
        y = -(u - self.cx) * x / self.f             # left
        return x, y

    def to_image(self, x, y):
        v = self.horizon + self.height_cm * self.f / np.maximum(x, 1e-3)
        u = self.cx - y * self.f / np.maximum(x, 1e-3)
        return u, v


@dataclass
class LaneResult:
    rows: np.ndarray          # image rows used (640x360 copy)
    cols: np.ndarray          # centre column in each row
    left: np.ndarray
    right: np.ndarray
    floor: np.ndarray         # (k, 2) centre points on the floor, cm, near -> far
    half_width_cm: float
    ok: bool
    mask: np.ndarray | None = None


class LaneFinder:
    def __init__(self, cam: Camera | None = None, top_margin: int = 14, min_rows: int = 25):
        self.cam = cam or Camera()
        self.top_margin = top_margin
        self.min_rows = min_rows
        self.prev_center = None

    def road_mask(self, small: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        green = (h >= 35) & (h <= 95) & (s > 60) & (v > 45)
        yellow = (h >= 10) & (h < 35) & (s > 80) & (v > 80)
        red = ((h < 10) | (h > 165)) & (s > 90) & (v > 60)
        white = (s < 60) & (v >= 150)
        dark = (v < 125) & ~green & ~yellow & ~red   # the mat's asphalt is dark blue-grey
        road = dark.astype(np.uint8)
        road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        road[white & (cv2.dilate(road, np.ones((3, 3), np.uint8)) == 0)] = 0
        road = cv2.morphologyEx(road, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        road[: int(self.cam.horizon) + self.top_margin] = 0
        return road

    def find(self, frame: np.ndarray) -> LaneResult:
        cam = self.cam
        small = cv2.resize(frame, (cam.w, cam.h), interpolation=cv2.INTER_AREA)
        road = self.road_mask(small)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(road, 8)
        # the region under the car: most pixels in the bottom band near the previous centre
        band = lab[cam.h - 30:]
        guess = int(self.prev_center) if self.prev_center is not None else cam.w // 2
        cols = slice(max(0, guess - 200), min(cam.w, guess + 200))
        ids, counts = np.unique(band[:, cols][band[:, cols] > 0], return_counts=True)
        if len(ids) == 0:
            return LaneResult(np.array([]), np.array([]), np.array([]), np.array([]), np.zeros((0, 2)), float("nan"), False, road)
        comp = lab == ids[np.argmax(counts)]
        rows, cs, ls, rs = [], [], [], []
        c = float(guess)
        for r in range(cam.h - 1, int(cam.horizon) + self.top_margin, -2):
            xs = np.flatnonzero(comp[r])
            if len(xs) < 6:
                if rows:
                    break
                continue
            # the run that contains (or is closest to) the running centre
            splits = np.flatnonzero(np.diff(xs) > 3)
            starts = np.concatenate([[0], splits + 1])
            ends = np.concatenate([splits, [len(xs) - 1]])
            runs = [(xs[a], xs[b]) for a, b in zip(starts, ends)]
            lo, hi = min(runs, key=lambda ab: 0 if ab[0] <= c <= ab[1] else min(abs(ab[0] - c), abs(ab[1] - c)))
            if hi - lo < 4:
                break
            if rows and (abs((lo + hi) / 2 - c) > 40):
                break
            c = (lo + hi) / 2
            rows.append(r); cs.append(c); ls.append(lo); rs.append(hi)
        rows, cs, ls, rs = map(np.array, (rows, cs, ls, rs))
        ok = len(rows) >= self.min_rows // 2
        floor = np.zeros((0, 2))
        hw = float("nan")
        if ok:
            # rows touching the picture's side are cut by the frame edge, not by the road
            full = (ls > 1) & (rs < cam.w - 2)
            x, y = cam.to_floor(cs, rows)
            floor = np.stack([x, y], 1)
            if full.any():
                xl, yl = cam.to_floor(ls[full], rows[full])
                xr, yr = cam.to_floor(rs[full], rows[full])
                hw = float(np.median(np.abs(yl - yr)) / 2)
            self.prev_center = cs[0]
        return LaneResult(rows, cs, ls, rs, floor, hw, ok, road)


def draw_overlay(frame: np.ndarray, res: LaneResult, wheel: float, speed: float, cam: Camera,
                 note: str = "") -> np.ndarray:
    out = frame.copy()
    sx, sy = frame.shape[1] / cam.w, frame.shape[0] / cam.h
    if res.ok and len(res.rows):
        pts = np.stack([res.cols * sx, res.rows * sy], 1).astype(np.int32)
        cv2.polylines(out, [pts], False, (0, 230, 255), max(3, int(6 * sx / 3)), cv2.LINE_AA)
        for col in (res.left, res.right):
            p2 = np.stack([col * sx, res.rows * sy], 1).astype(np.int32)
            cv2.polylines(out, [p2], False, (255, 200, 0), max(1, int(2 * sx / 3)), cv2.LINE_AA)
    H, W = out.shape[:2]
    s = W / 1920
    cv2.rectangle(out, (int(20 * s), int(20 * s)), (int(560 * s), int(190 * s)), (20, 20, 20), -1)
    cv2.putText(out, f"WHEEL {wheel:5.1f}%", (int(40 * s), int(85 * s)), cv2.FONT_HERSHEY_SIMPLEX, 1.6 * s, (255, 255, 255), max(1, int(3 * s)), cv2.LINE_AA)
    cv2.putText(out, f"SPEED {speed:5.1f}%", (int(40 * s), int(160 * s)), cv2.FONT_HERSHEY_SIMPLEX, 1.6 * s, (255, 255, 255), max(1, int(3 * s)), cv2.LINE_AA)
    # steering gauge: 0% full left, 50% straight, 100% full right
    gx, gy, gw = int(W / 2 - 300 * s), int(H - 70 * s), int(600 * s)
    cv2.rectangle(out, (gx, gy), (gx + gw, gy + int(24 * s)), (40, 40, 40), -1)
    cv2.line(out, (gx + gw // 2, gy - int(6 * s)), (gx + gw // 2, gy + int(30 * s)), (200, 200, 200), max(1, int(2 * s)))
    px = gx + int(gw * wheel / 100)
    cv2.circle(out, (px, gy + int(12 * s)), int(14 * s), (0, 230, 255), -1)
    if note:
        cv2.putText(out, note, (int(40 * s), int(240 * s)), cv2.FONT_HERSHEY_SIMPLEX, 1.1 * s, (0, 0, 255), max(1, int(2 * s)), cv2.LINE_AA)
    return out


class DashFinder:
    """Follows the white dashed centre line: white blobs that are dash-sized on the floor,
    chained from the one nearest the car, each next dash a few cm further on and in about the
    same direction. Long white shapes (edge lines, curbs, the start line) are left out."""

    def __init__(self, cam: Camera | None = None, gap=(1.5, 9.0), max_turn_deg=50.0, max_len_cm=7.0):
        self.cam = cam or Camera()
        self.gap = gap
        self.max_turn = np.radians(max_turn_deg)
        self.max_len = max_len_cm
        self.prev = None            # previous chain (floor points), for picking the first dash
        self.dark_lines = False     # True on white/pink boards (black dashes)
        self.edge_px = (np.zeros(0, int), np.zeros(0, int))
        self.edge_floor = np.zeros((0, 2))

    def blobs(self, small):
        """All white blobs at once: each pixel goes to the floor, then per-blob sums give the
        centre and spread (no Python loop over pixels)."""
        cam = self.cam
        k = cam.w / 640
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        # which board? the class has a grey mat with WHITE dashes, and white / pink kapa boards with
        # BLACK dashes: look at the floor right in front of the car and pick what to search for
        below = hsv[int(cam.h * 0.80):, int(cam.w * 0.3):int(cam.w * 0.7), 2]
        floor_v = float(np.median(below)) if below.size else 0.0
        self.dark_lines = floor_v > 140
        if self.dark_lines:
            white = (hsv[..., 2] < min(110, 0.55 * floor_v)).astype(np.uint8)
        else:
            white = ((hsv[..., 1] < 70) & (hsv[..., 2] > 150)).astype(np.uint8)
        white[: int(cam.horizon + 6 * k)] = 0
        n, lab, st, _ = cv2.connectedComponentsWithStats(white, 8)
        if n <= 1:
            self.edge_px = (np.zeros(0, int), np.zeros(0, int)); self.edge_floor = np.zeros((0, 2))
            return []
        ys, xs = np.nonzero(lab)
        L = lab[ys, xs]
        fx, fy = cam.to_floor(xs.astype(float), ys.astype(float))
        cnt = np.bincount(L, minlength=n).astype(float)
        sx, sy = np.bincount(L, fx, n), np.bincount(L, fy, n)
        sxx, syy, sxy = np.bincount(L, fx * fx, n), np.bincount(L, fy * fy, n), np.bincount(L, fx * fy, n)
        c = np.maximum(cnt, 1)
        mx, my = sx / c, sy / c
        vxx, vyy, vxy = sxx / c - mx * mx, syy / c - my * my, sxy / c - mx * my
        tr, det = vxx + vyy, vxx * vyy - vxy * vxy
        disc = np.sqrt(np.maximum(tr * tr / 4 - det, 0))
        l1, l2 = tr / 2 + disc, np.maximum(tr / 2 - disc, 0)
        length, width = 4 * np.sqrt(np.maximum(l1, 0)), 4 * np.sqrt(l2)
        minx = np.full(n, np.inf)
        np.minimum.at(minx, L, fx)
        keep = (cnt >= max(2, 6 * k * k)) & (length <= self.max_len) & (width <= 2.5) & (minx <= 70)
        keep[0] = False
        # the road EDGES: long lines (longer than a dash), close enough to matter
        edge = (cnt >= max(10, 20 * k * k)) & (length > self.max_len) & (minx <= 60)
        edge[0] = False
        sel = edge[L]
        self.edge_px = (xs[sel], ys[sel])                       # picture pixels of the edge lines
        self.edge_floor = np.stack([fx[sel], fy[sel]], 1) if sel.any() else np.zeros((0, 2))
        ang = 0.5 * np.arctan2(2 * vxy, vxx - vyy)
        return [(np.array([mx[i], my[i]]), np.array([np.cos(ang[i]), np.sin(ang[i])]), length[i])
                for i in np.flatnonzero(keep)]

    def find(self, frame):
        cam = self.cam
        small = frame if frame.shape[1] == cam.w else cv2.resize(frame, (cam.w, cam.h), interpolation=cv2.INTER_AREA)
        bl = self.blobs(small)
        if not bl:
            self.prev = None
            return np.zeros((0, 2)), bl
        C = np.array([b[0] for b in bl])
        # first dash: near the car; near where the last chain passed, if there was one
        if self.prev is not None and len(self.prev) >= 2:
            ref = self.prev[0]
            score = np.hypot(*(C - ref).T) + 0.2 * C[:, 0]
        else:
            score = C[:, 0] + 1.5 * np.abs(C[:, 1])
        order = [int(np.argmin(score))]
        if C[order[0], 0] > 30:
            self.prev = None
            return np.zeros((0, 2)), bl
        direction = None
        used = set(order)
        while True:
            cur = C[order[-1]]
            best, bj = 1e9, None
            for j in range(len(C)):
                if j in used:
                    continue
                d = C[j] - cur
                dist = np.hypot(*d)
                if not (self.gap[0] <= dist <= self.gap[1]) or d[0] < -1.0:
                    continue
                ang = np.arctan2(d[1], d[0])
                if direction is not None:
                    turn = abs((ang - direction + np.pi) % (2 * np.pi) - np.pi)
                    if turn > self.max_turn:
                        continue
                    cost = dist + 8 * turn
                else:
                    cost = dist + 4 * abs(ang)
                if cost < best:
                    best, bj = cost, j
            if bj is None:
                break
            d = C[bj] - cur
            ang = np.arctan2(d[1], d[0])
            direction = ang if direction is None else direction + 0.7 * ((ang - direction + np.pi) % (2 * np.pi) - np.pi)
            order.append(bj)
            used.add(bj)
        chain = C[order]
        self.prev = chain if len(chain) >= 2 else None
        return chain, bl

# ---- end of lane finder ----

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilot10 as PILOT       # the driver (eyes + speed/turn sensing + planner). pilot.py must sit next to this file
CFG = {
    "car_ip": "172.16.11.1", "port": 23458, "rtsp": "rtsp://172.16.11.1/live/ch00_1",
    "steer_left": 0x40, "steer_right": 0xC0,          # swap these if the car steers the wrong way
    "throttle_max": 0xFF,                             # byte at 100 % (0xA0 crawled on the real track, 20 Dec)
    "max_steer_deg": 19.0, "v_max_cm_s": 83.0,
    "auto_speed_pct": 25, "test_throttle_pct": 40,
    "cmd_hz": 20, "watchdog_s": 0.3, "launch_s": 0.4, "recover_s": 0.6,
    "look_bend": 15.0, "look_min": 9.0,
    "steer_mode": "pursuit", "stanley_k": 1.0, "stanley_near": 8.0,          # target closer in bends (tested on the board #1 photo)
}
cfg_file = HERE / "car_config.json"
if cfg_file.exists():
    CFG.update(json.loads(cfg_file.read_text()))

BASE = bytearray.fromhex("ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99")


def packet(steer: int, thr: int) -> bytes:
    p = BASE[:]
    p[9], p[10] = steer & 0xFF, thr & 0xFF
    p[14] = p[9] ^ p[10] ^ p[11]
    return bytes(p)


def wheel_to_byte(w: float) -> int:          # 0 = full left, 50 straight, 100 = full right
    a, b = CFG["steer_left"], CFG["steer_right"]
    return int(round(a + (b - a) * np.clip(w, 0, 100) / 100))


def speed_to_byte(s: float) -> int:          # 0..100 % forward
    return int(round(0x80 + (CFG["throttle_max"] - 0x80) * np.clip(s, 0, 100) / 100))


def wheel_to_deg(w: float) -> float:         # + = left
    return (50 - w) / 50 * CFG["max_steer_deg"]


HEB = {"ק": "e", "ר": "r", "א": "t", "ט": "y", "ו": "u", "ן": "i", "ם": "o", "פ": "p", "ש": "a", "ד": "s", "ג": "d", "כ": "f",
       "ע": "g", "י": "h", "ח": "j", "ל": "k", "ך": "l", "ז": "z", "ס": "x", "ב": "c", "ה": "v", "נ": "b", "מ": "n", "צ": "m"}
ARROWS = {0x250000: "a", 0x260000: "w", 0x270000: "d", 0x280000: "s"}     # Windows: left, up, right, down


def norm_key(code: int) -> int:
    """One key code from the window -> the plain letter on that key (255 = no key).
    The keys work the same when the keyboard is set to Hebrew, with Caps Lock on, and with the arrow keys."""
    if code is None or code < 0 or code == 255:
        return 255
    if code in ARROWS:
        return ord(ARROWS[code])
    ch = None
    if 0x05D0 <= code <= 0x05EA:
        ch = chr(code)
    elif 0xE0 <= code <= 0xFA:
        try:
            ch = bytes([code]).decode("cp1255")
        except Exception:
            ch = None
    if ch is not None:
        return ord(HEB[ch]) if ch in HEB else 255
    if code == 39:                      # the ' key is where W sits on a Hebrew keyboard
        return ord("w")
    if code < 128:
        return code
    return 255


class Keys:
    """Is a drive key held down RIGHT NOW? (W A S D or the arrows.)  Driving by hand works like a game:
    the car moves only while the key is down.
    On Windows the real key state is read (GetAsyncKeyState), and only while the Race window is the one in front.
    Anywhere else, or if that reading turns out not to work, the keyboard's own auto-repeat is used instead:
    a key counts as held while its repeats keep coming."""
    VK = {"w": (0x57, 0x26), "s": (0x53, 0x28), "a": (0x41, 0x25), "d": (0x44, 0x27)}

    def __init__(self, state_fn=None, front_fn=None):
        self.t_last, self.count = {}, {}
        self.api, self.front = state_fn, front_fn      # (vk) -> bool down,  () -> id of the window in front
        self.api_ok = state_fn is not None
        self.hwnd = None
        self.miss = 0
        if state_fn is None and sys.platform == "win32":
            try:
                import ctypes
                u = ctypes.windll.user32
                u.GetAsyncKeyState.restype = ctypes.c_short
                self.api = lambda vk: bool(u.GetAsyncKeyState(int(vk)) & 0x8000)
                self.front = lambda: int(u.GetForegroundWindow() or 0)
                self.api(0x57); self.front()
                self.api_ok = True
            except Exception as e:
                print("[keys] real key state not available, using key repeat:", repr(e))
                self.api, self.front, self.api_ok = None, None, False

    def _down(self, k):
        try:
            return any(self.api(vk) for vk in self.VK[k])
        except Exception:
            self.api_ok = False
            return False

    def event(self, ch, now):
        """A key press (or an auto-repeat of it) arrived from the Race window."""
        if self.api_ok and self.front is not None:
            try:
                self.hwnd = self.front()               # a key arrived, so the window in front right now is ours
            except Exception:
                self.api_ok = False
        if ch in self.VK:
            if now - self.t_last.get(ch, -9.0) > 0.6:
                self.count[ch] = 0
            self.count[ch] = self.count.get(ch, 0) + 1
            self.t_last[ch] = now
            if self.api_ok:                            # self-check: the key just arrived, so it must read as down
                if self._down(ch):
                    self.miss = 0
                else:
                    self.miss += 1
                    if self.miss >= 3:
                        self.api_ok = False
                        print("[keys] the real key state does not answer - using key repeat instead")

    def held(self, k, now):
        if self.api_ok:
            try:
                if self.hwnd is None or self.front() != self.hwnd:
                    return False                       # another window is in front: nothing is held for the car
            except Exception:
                self.api_ok = False
                return False
            return self._down(k)
        gap = 0.6 if self.count.get(k, 0) < 2 else 0.25    # the first repeat comes late (the keyboard's repeat delay)
        return (now - self.t_last.get(k, -9.0)) < gap

    def any(self, now):
        return any(self.held(k, now) for k in self.VK)


class CarLink:
    """Sends the command at once when the app sets it, and repeats it cmd_hz times a second.
    Safety lives HERE, in the sending thread, so a stalled window or loop can't bypass it:
      - watchdog: no new video frame for watchdog_s  -> throttle off
      - heartbeat: the app loop didn't set a command for watchdog_s -> throttle off
      - launch ramp from standstill"""

    def __init__(self, send: bool, frame_time=lambda: time.perf_counter()):
        self.send = send
        self.frame_time = frame_time          # arrival time of the newest video frame
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.replies = []                     # (time, sender, hex) of what the car sends back, if anything (battery?)
        self.n_replies = 0
        self.want = (50.0, 0.0)
        self.raw = None                       # (steer byte, throttle byte): the automatic test sends exact bytes
        self.t_set = time.perf_counter()
        self.out = (50.0, 0.0)
        self.allow = True
        self.moving_since = None
        self.lock = threading.Lock()
        self.run = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _send_now(self):
        with self.lock:
            now = time.perf_counter()
            w, s = self.want
            self.allow = (now - self.frame_time() < CFG["watchdog_s"]) and (now - self.t_set < CFG["watchdog_s"])
            if self.raw is not None:
                sb, tb = self.raw
                if not self.allow:
                    tb = 0x80
                self.out = (w, s)
                if self.send:
                    try:
                        self.sock.sendto(packet(sb, tb), (CFG["car_ip"], CFG["port"]))
                    except OSError:
                        pass
                return
            if not self.allow:
                s = 0.0
            if s > 0:                        # launch ramp
                self.moving_since = self.moving_since or now
                s *= min(1.0, (now - self.moving_since) / max(CFG["launch_s"], 1e-3))
            else:
                self.moving_since = None
            self.out = (w, s)
            if self.send:
                try:
                    self.sock.sendto(packet(wheel_to_byte(w), speed_to_byte(s)), (CFG["car_ip"], CFG["port"]))
                except OSError:
                    pass

    def _listen(self):
        """Does the car send anything back (battery? status?). Only looks when a packet is already waiting, so sending
        is never held up. Whatever comes is kept for car_replies.csv."""
        for _ in range(20):
            try:
                if not select.select([self.sock], [], [], 0)[0]:
                    return
                data, addr = self.sock.recvfrom(4096)
            except Exception:
                return
            self.n_replies += 1
            if len(self.replies) < 3000:
                self.replies.append((time.perf_counter(), "%s:%s" % addr[:2], data[:96].hex()))

    def _loop(self):
        while self.run:
            self._send_now()
            self._listen()
            time.sleep(1.0 / CFG["cmd_hz"])

    def set(self, w, s):
        """A new command goes out at once; an unchanged one at most every 20 ms (the loop can spin much faster than
        the car needs: 187 packets a second were measured with the light pilot, the old ones sent 58-86)."""
        now = time.perf_counter()
        key = (round(float(w), 1), round(float(s), 1), self.raw)
        self.want = (float(w), float(s))
        self.t_set = now
        if key != getattr(self, "_last_key", None) or now - getattr(self, "_last_tx", 0.0) >= 0.02:
            self._last_key, self._last_tx = key, now
            self._send_now()                  # don't wait for the next tick

    def stop(self):
        self.raw = None
        self.want = (50.0, 0.0)
        if self.send:
            for _ in range(5):
                try:
                    self.sock.sendto(packet(wheel_to_byte(50), 0x80), (CFG["car_ip"], CFG["port"]))
                except OSError:
                    pass
                time.sleep(0.02)

    def close(self):
        self.stop()
        self.run = False


class AvCap:
    """The car's video read with PyAV instead of OpenCV. Three other teams got 0.15-0.18 s picture delay this way on the same
    car. Used ONLY if the app measured the car answering 0.6 s late or more with the OpenCV reader. Same few calls as
    cv2.VideoCapture, so the reader thread does not care which one it has."""

    def __init__(self, src):
        import av
        opts = {"rtsp_transport": "udp", "fflags": "nobuffer", "flags": "low_delay", "max_delay": "0", "reorder_queue_size": "0"}
        self.c = av.open(src, options=opts, timeout=(5.0, 3.0))
        self.s = self.c.streams.video[0]
        try:
            self.s.thread_type = "SLICE"                    # never frame threads: each one holds the picture back a frame
            self.s.codec_context.thread_count = 1
        except Exception:
            pass
        self.it = self.c.decode(self.s)
        self.ok = True

    def isOpened(self):
        return self.ok

    def read(self):
        try:
            fr = next(self.it)
            return True, fr.to_ndarray(format="bgr24")
        except Exception:
            self.ok = False                                 # the stream ended or stalled: the reader thread connects again
            return False, None

    def get(self, prop):
        return 1.0 if prop == cv2.CAP_PROP_N_THREADS else 0.0

    def set(self, prop, value):
        return False

    def release(self):
        self.ok = False
        try:
            self.c.close()
        except Exception:
            pass


class Video:
    """Newest frame + the time it arrived. A file plays at its own speed (for testing without the car)."""

    def __init__(self, src: str, is_file: bool):
        # The stream is opened inside the reader thread: opening an RTSP stream that is not there
        # yet can block for ~30 s, and the window must appear at once ("waiting for video...").
        self.src = src
        self.cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG) if is_file else None
        self.is_file = is_file
        self.fps = (self.cap.get(cv2.CAP_PROP_FPS) if self.cap is not None else 0) or 25.0
        self.frame, self.t, self.n = None, 0.0, 0
        self.paused = False                  # the watchdog test pretends the video stopped
        self.writer = None                   # when set, EVERY frame that arrives is recorded (+ its time)
        self.frame_log = None
        self.jpg_dir = None                  # when set, every frame is ALSO saved as a JPEG (survives a crash)
        self.lock = threading.Lock()
        self.run = True
        self.dec_threads = None              # decoder threads OpenCV really uses (1 = no extra picture delay)
        self.one_thread = False              # True when the app managed to ask for one decoder thread
        self.reconnects = 0
        self.t_last_ok = time.perf_counter()
        self.opened_at = None
        self.backend = "opencv"              # "pyav" after the app saw the car answer late with OpenCV (see App.maybe_other_reader)
        self.av_fails = 0
        try:
            import av                        # noqa: F401  (only there if Race App.bat could install it)
            self.av_ok = True
        except Exception:
            self.av_ok = False
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def use_pyav(self):
        """Switch to the other reader. The stream is closed here; the reader thread opens it again with PyAV."""
        if not self.av_ok or self.is_file or self.backend == "pyav":
            return False
        self.backend = "pyav"
        self.switch = True                   # the reader thread closes the OpenCV stream itself (it may be inside read())
        return True

    def _open_live(self):
        """Open the car's video with ONE decoder thread. FFmpeg's default is one thread per CPU core, and every extra thread
        holds the live picture back by one frame: measured here, 20 threads = 0.85 s late, 1 thread = 0.08 s (plus the camera)."""
        c = None
        self.one_thread = False
        if self.backend == "pyav":
            try:
                c = AvCap(self.src)
                self.one_thread, self.dec_threads = True, 1.0
                print("[video] connected with the other reader (PyAV)")
                return c
            except Exception as e:
                self.av_fails += 1
                print("[video] the other reader (PyAV) could not open the video: %r" % (e,))
                if self.av_fails >= 3:
                    self.backend = "opencv"
                    print("[video] back to the OpenCV reader")
                return None
        try:
            want = [cv2.CAP_PROP_N_THREADS, 1, cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000]
            c = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG, want)
            self.one_thread = True
        except Exception as e:
            print("[video] this OpenCV (%s) cannot be asked for one decoder thread: %r" % (cv2.__version__, e))
            c = None
        if c is None or not c.isOpened():
            if c is not None:
                try:
                    c.release()
                except Exception:
                    pass
            if not self.one_thread:
                try:
                    c = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG)
                except Exception:
                    c = None
            else:
                c = None
        if c is not None and c.isOpened():
            try:
                c.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self.dec_threads = c.get(cv2.CAP_PROP_N_THREADS)
            except Exception:
                pass
            print("[video] connected. OpenCV %s, decoder threads: %s%s" % (
                cv2.__version__, self.dec_threads, "" if self.one_thread else "  (NOT one thread: the picture arrives late)"))
            return c
        return None

    def _loop(self):
        while self.run:
            if self.cap is None or not self.cap.isOpened():
                if self.cap is not None:                             # a stream that closed itself: let go of it before opening again
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                    self.cap = None
                    if not self.is_file:
                        self.reconnects += 1
                        print("[video] the video stopped - connecting again (%d)" % self.reconnects)
                c = self._open_live() if not self.is_file else cv2.VideoCapture(self.src, cv2.CAP_FFMPEG)
                if c is None or not c.isOpened():
                    time.sleep(0.5)
                    continue
                self.cap = c
                self.opened_at = self.t_last_ok = time.perf_counter()
            if getattr(self, "switch", False):                       # the app asked for the other reader
                self.switch = False
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None
                self.t_last_ok = time.perf_counter()
                continue
            ok, f = self.cap.read()
            if not ok:
                if self.is_file:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                elif time.perf_counter() - self.t_last_ok > 2.5:      # the stream died: connect again by itself
                    if self.backend == "pyav":
                        self.av_fails += 1
                        if self.av_fails >= 3:                       # the other reader gives no pictures here: back to OpenCV
                            self.backend = "opencv"
                            print("[video] the other reader (PyAV) gave no pictures 3 times - back to the OpenCV reader")
                    self.reconnects += 1
                    print("[video] no picture for %.1f s - connecting again (%d)" % (time.perf_counter() - self.t_last_ok, self.reconnects))
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                    self.cap = None
                    self.t_last_ok = time.perf_counter()
                    continue
                time.sleep(0.01)
                continue
            self.t_last_ok = time.perf_counter()
            if self.backend == "pyav":
                self.av_fails = 0
            if not self.paused:
                with self.lock:
                    self.frame, self.t, self.n = f, time.perf_counter(), self.n + 1
                jd = self.jpg_dir
                if jd is not None:
                    try:
                        cv2.imwrite(str(jd / f"{self.n:06d}.jpg"), cv2.resize(f, (640, 360)), [cv2.IMWRITE_JPEG_QUALITY, 80])
                    except Exception:
                        pass
                if self.writer is not None:
                    self.writer.write(cv2.resize(f, (1280, 720)))
                    if self.frame_log is not None:
                        self.frame_log.write(f"{self.n},{self.t:.4f}\n")
            if self.is_file:
                time.sleep(1 / self.fps)

    def get(self):
        with self.lock:
            return self.frame, self.n, self.t

    def close(self):
        """Stop the reader thread FIRST, then let go of the video. (v10 let go while the thread could still be reading:
        with the video dead - car off - that crashed the program on closing, before the last zip was written.)"""
        self.run = False
        th = getattr(self, "th", None)
        if th is not None:
            th.join(timeout=4.5)                 # a read on a dead video gives up after 3 s
        if self.cap is not None and (th is None or not th.is_alive()):
            try:
                self.cap.release()
            except Exception:
                pass


class SpeedEstimate:
    """Speed from the commands and the car model (until visual speed is added): first-order lag."""

    def __init__(self):
        self.v = 0.0
        self.last = time.perf_counter()

    def update(self, speed_pct):
        now = time.perf_counter()
        dtt, self.last = now - self.last, now
        target = CFG["v_max_cm_s"] * speed_pct / 100
        tau = 0.30 if target > self.v else 0.60
        self.v += (target - self.v) * min(1.0, dtt / tau)
        return self.v


def pure_pursuit(target, wheelbase=3.8):
    x, y = target
    L2 = x * x + y * y
    if L2 < 1e-6:
        return 50.0
    steer = np.degrees(np.arctan(2 * y / L2 * wheelbase))
    return float(np.clip(50 - 50 * steer / CFG["max_steer_deg"], 0, 100))


def stanley(pts, v):
    """Follow the line itself (not a point on it): steer by the line's direction a bit ahead
    plus a correction for how far the car is from the line right now. Doesn't cut corners the
    way chasing one point does."""
    e = float(np.interp(7.0, pts[:, 0], pts[:, 1])) if pts[0, 0] <= 7.0 <= pts[-1, 0] else float(pts[0, 1])
    a = point_at(pts, CFG["stanley_near"])
    b = point_at(pts, CFG["stanley_near"] + 6.0)
    psi = np.arctan2(b[1] - a[1], b[0] - a[0])
    steer = np.degrees(psi + np.arctan(CFG["stanley_k"] * e / (max(v, 5.0) * 0.1)))
    return float(np.clip(50 - 50 * steer / CFG["max_steer_deg"], 0, 100))


def lookahead(pts, v):
    """How far ahead the target sits: further when fast, closer when the line bends (so the car
    turns in time instead of cutting straight at the wall)."""
    base = 16 + 0.2 * v
    if len(pts) >= 3:
        d = np.diff(pts, axis=0)
        hd = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        seg = np.hypot(d[:, 0], d[:, 1])
        far = np.cumsum(seg) <= 25
        if far.sum() >= 2:
            k = abs(hd[far][-1] - hd[far][0]) / max(seg[far].sum(), 1.0)
            base = base / (1 + CFG["look_bend"] * k)
    return float(np.clip(base, CFG["look_min"], 30.0))


def point_at(path, dist):
    pts = np.vstack([[0.0, 0.0], path])
    seg = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.cumsum(seg)
    if cum[-1] < dist:
        return path[-1]
    j = int(np.searchsorted(cum, dist))
    a = (dist - (cum[j - 1] if j else 0)) / max(seg[j], 1e-9)
    return pts[j] + a * (pts[j + 1] - pts[j])


AUTO_STEPS = [  # (what, steering byte, throttle byte, seconds). The car rests between moves.
    ("still (camera noise)", 0x80, 0x80, 2.0),
    ("forward 50%", 0x80, 0xC0, 0.6), ("rest", 0x80, 0x80, 1.5),
    ("forward 100%", 0x80, 0xFF, 0.6), ("rest", 0x80, 0x80, 1.5),
    ("reverse 50%", 0x80, 0x40, 0.6), ("rest", 0x80, 0x80, 1.5),
    ("reverse 100%", 0x80, 0x00, 0.6), ("rest", 0x80, 0x80, 1.5),
    ("brake: forward 100%", 0x80, 0xFF, 0.7), ("brake: full reverse", 0x80, 0x00, 0.25), ("rest", 0x80, 0x80, 1.5),
    ("coast: forward 100%", 0x80, 0xFF, 0.7), ("coast: let go", 0x80, 0x80, 1.5),
    ("steer 0x40, slow", 0x40, 0xB0, 1.0), ("rest", 0x80, 0x80, 1.0),
    ("steer 0xC0, slow", 0xC0, 0xB0, 1.0), ("rest", 0x80, 0x80, 1.5),
]

CIRCLE_STEPS = [  # turning-circle test (T, then 9): does the steering turn tighter with a bigger byte than 0x40 / 0xC0?
    # OURS (20 Dec): full left turns on about 20 cm, full right on 8.5. Another team's car turned 25 % tighter to the left at byte 0x01.
    # Each circle starts with the short push this car needs, then rolls at 0x9A (turned wheels scrub: less throttle only crawls).
    ("start LEFT, byte 0x40", 0x40, 0xA4, 0.5), ("circle LEFT, byte 0x40", 0x40, 0x9A, 4.0), ("rest", 0x80, 0x80, 1.2),
    ("start LEFT, byte 0x00", 0x00, 0xA4, 0.5), ("circle LEFT, byte 0x00", 0x00, 0x9A, 4.0), ("rest", 0x80, 0x80, 1.2),
    ("start RIGHT, byte 0xC0", 0xC0, 0xA4, 0.5), ("circle RIGHT, byte 0xC0", 0xC0, 0x9A, 4.0), ("rest", 0x80, 0x80, 1.2),
    ("start RIGHT, byte 0xFF", 0xFF, 0xA4, 0.5), ("circle RIGHT, byte 0xFF", 0xFF, 0x9A, 4.0), ("rest", 0x80, 0x80, 1.2),
]


def analyse_auto(folder: Path, video_file: Path, frames_csv: Path, cmds: list) -> str:
    """From the recorded video: per step, did the car move, how long after the command, which way."""
    times = []
    for line in frames_csv.read_text().splitlines()[1:]:
        try:
            times.append(float(line.split(",")[1]))
        except (IndexError, ValueError):
            pass
    cap = cv2.VideoCapture(str(video_file))
    prev, mo, i = None, [], 0
    while True:
        ok, f = cap.read()
        if not ok or i >= len(times):
            break
        g = cv2.cvtColor(cv2.resize(f, (192, 108)), cv2.COLOR_BGR2GRAY)
        if prev is not None:
            fl = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 2, 13, 2, 5, 1.1, 0)
            h, w = g.shape
            ys, xs = np.mgrid[0:h, 0:w]
            rx, ry = xs - w / 2, ys - h / 2
            r = np.hypot(rx, ry) + 1e-6
            mo.append((times[i], float(np.median((fl[..., 0] * rx + fl[..., 1] * ry) / r)),
                       float(np.median(fl[..., 0])), float(np.median(np.hypot(fl[..., 0], fl[..., 1])))))
        prev, i = g, i + 1
    cap.release()
    with open(folder / "auto_motion.csv", "w") as fh:
        fh.write("time,forward_zoom,sideways,flow\n")
        for row in mo:
            fh.write("%.4f,%.4f,%.4f,%.4f\n" % row)
    out = [f"AUTOMATIC CAR TEST  {dt.datetime.now():%Y-%m-%d %H:%M}", f"video frames analysed: {len(mo) + 1}"]
    if len(times) > 2:
        gaps = np.diff(times)
        out.append(f"video: {1/np.median(gaps):.1f} fps, biggest gap {1000*gaps.max():.0f} ms")
    if not mo or not cmds:
        out.append("no video or no commands recorded - was the car's video running?")
        return "\n".join(out)
    noise = [m[3] for m in mo if cmds[0][0] <= m[0] < cmds[1][0]]
    thr = (float(np.median(noise)) if noise else 0.05) * 3 + 0.08
    out.append(f"camera still-noise {np.median(noise) if noise else float('nan'):.3f} px/frame; 'moving' above {thr:.3f}")
    out.append("")
    out.append(f"{'step':26s} moved  starts after   forward  turn(+=left)  peak flow")
    for k, (t, what, sb, tb) in enumerate(cmds):
        if what == "rest" or k == 0:
            continue
        t_end = cmds[k + 1][0] if k + 1 < len(cmds) else t + 2.0
        seg = [m for m in mo if t <= m[0] < t_end + 0.6]
        if not seg:
            out.append(f"{what:26s} (no frames)"); continue
        mv = [m for m in seg if m[3] > thr]
        onset = f"{(mv[0][0] - t)*1000:6.0f} ms" if mv else "      -  "
        out.append(f"{what:26s} {'YES' if mv else 'no '}   {onset}    {np.mean([m[1] for m in seg]):+6.2f}   {np.mean([m[2] for m in seg]):+6.2f}      {max(m[3] for m in seg):5.2f}")
    return "\n".join(out)


def show_in_explorer(path):
    """Open a File Explorer window with the file selected (Windows), so nobody has to search for it."""
    try:
        if sys.platform.startswith("win"):
            import subprocess
            subprocess.Popen(["explorer", "/select,", str(path)])
    except Exception:
        pass


H_TEST_CM = 15.0        # key H: the laptop's front edge this far in front of the CAMERA (his ruler is 15 cm: camera at its end)


def edge_row(small):
    """Row (640x360 picture) of the strongest dark-above / bright-below edge in the middle of the picture, or None."""
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    band = g[:, 220:420]
    d = band[4:] - band[:-4]                              # + = brighter below
    prof = np.median(d, axis=1)
    lo, hi = 150, 352
    r = int(np.argmax(prof[lo:hi])) + lo
    if prof[r] < 12.0:
        return None
    return float(r + 2)


class App:
    def __init__(self, args):
        self.send = args.video is None
        self.video = Video(args.video or CFG["rtsp"], args.video is not None)
        self.car = CarLink(self.send, frame_time=lambda: self.video.t if self.video.frame is not None else 0.0)
        self.cam = Camera()
        self.cam.f, self.cam.horizon, self.cam.height_cm = 270.0, 195.0, 3.1     # REAL (our car, 20 Dec) - same as the pilot
        self.finder = DashFinder(self.cam)                     # (old line finder: only its drawing slots are still used)
        self.finder.edge_floor = np.zeros((0, 2))
        self.pilot = PILOT.Pilot()
        self._h_meas = None; self._h_show = 0.0; self._h_row = None
        try:                                             # camera height row measured with key H (kept between runs)
            hz = float((HERE / "horizon.txt").read_text().split()[0])
            if 185.0 <= hz <= 225.0:
                self.pilot.eyes.set_horizon(hz)
                print("[camera] using the row measured with H: %.0f" % hz)
        except Exception:
            pass
        self.pinfo = {}
        self._pilot_n = self._eyes_n = -1
        self._auto_cmd = (50.0, 0x80)
        self.pilot_ms = 0.0
        self._nopts = np.zeros((0, 2))
        self._pilot_err = 0
        self.speed = SpeedEstimate()
        self.state = "IDLE"
        self.charged_at = None                   # when the user said "I just charged the car" (key B), kept in charged_at.txt
        try:
            self.charged_at = float((HERE / "charged_at.txt").read_text().strip())
        except Exception:
            pass
        self.manual = [50.0, 0.0]            # by hand: [wheel 0..100, throttle % (below zero = reverse)]
        self.keys = Keys()
        self._hand_t = time.perf_counter()
        self.hud = None                      # the new dashboard (hud.py). If it cannot load, the old drawing is used
        self.old_view = False                # key V: the old dashboard with all the debug drawings
        self.left_extra = False              # key E: when the driver wants FULL left, send steering byte 0x00 instead of 0x40
                                             #   (another team's car turned 25 % tighter that way; ours: not measured yet)
        try:
            import hud as _hud
            self.hud = _hud.HUD()
        except Exception as e:
            print("[dashboard] new dashboard not available (%r) - using the old one" % (e,))
        self.resp = {"armed": False, "t_cmd": 0.0, "prev": None, "still_since": time.perf_counter(), "last": None, "all": []}
        self._hand_fwd_t = None              # when W (or S) went down, for the short start push by hand
        self._hand_block = False             # after SPACE / X: by hand re-arms only once every drive key was let go
        self._sp_prev, self._sp_v, self._sp_ok = None, 0.0, -9.0     # speed measured from the dashes while not racing
        self._hand_rec = False               # a recording that was started because the car was driven by hand
        self._hand_drove = 0.0               # seconds the throttle was on in this by-hand drive
        self.on_s = 0.0                      # seconds of live video (= the car is switched on) since the charge
        self._on_saved = 0.0
        try:
            ca, on = (HERE / "car_on_time.txt").read_text().split()[:2]
            if self.charged_at is not None and abs(float(ca) - self.charged_at) < 2.0:
                self.on_s = float(on)
        except Exception:
            pass
        self.test = None                     # (name, start time)
        self.test_msg = ""
        self.lost_since = None
        self.last_good = (50.0, 0.0)
        self.rec = None
        # saved NEXT TO THE APP (the Desktop can be redirected to OneDrive: files there were not found, 20 Dec)
        self.out_dir = HERE / "Races" / ("Race_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
        self.zip_thread = None
        self._flush_t = 0.0
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.log = open(self.out_dir / "telemetry.csv", "w", newline="")
        self.csv = csv.writer(self.log)
        self.csv.writerow(["time", "frame", "wheel", "speed", "steer_deg", "throttle_pct", "speed_est_cm_s",
                           "state", "frame_age_ms", "loop_ms", "line_found", "laps", "putbacks",
                           "pilot", "u", "thr_byte", "v_cm_s", "yaw_rad_s", "free_cm", "edges", "dashes", "dash_row", "specks",
                           "turn_r_left_cm", "turn_r_right_cm", "want_cm_s", "pilot_ms", "no_power", "answer_s", "decoder_threads", "delay_used_s", "horizon_read", "horizon_used", "extra_left", "steer_byte", "video_reader"])
        self.t0 = time.perf_counter()
        self.auto = None                      # running automatic test: {"t0", "k", "cmds", "stamp"}
        self.last_n = -1
        self.gaps = []
        from collections import deque
        self.hist = deque()
        self.gap_l = self.gap_r = self.gap_f = None
        self.race_t0 = None                   # G: the 1-minute race clock
        self.laps, self.putbacks, self.lap_times, self._lap_t = 0, 0, [], None

    # ---------------- control ----------------
    def auto_command(self, pts):
        if len(pts) >= 2 and pts[-1, 0] >= 8:
            self.lost_since = None
            if self.state == "RECOVER":
                self.state = "AUTO"
            look = lookahead(pts, self.speed.v)
            self.look = look
            if CFG["steer_mode"] == "stanley":
                w = stanley(pts, self.speed.v)
            else:
                w = pure_pursuit(point_at(pts, look))
            s = CFG["auto_speed_pct"]
            self.last_good = (w, s)
            return w, s
        # line lost: RECOVER, then STOP
        now = time.perf_counter()
        self.lost_since = self.lost_since or now
        if now - self.lost_since > CFG["recover_s"]:
            self.state = "STOP"
            return 50.0, 0.0
        self.state = "RECOVER"
        w0, _ = self.last_good
        fade = 1 - (now - self.lost_since) / CFG["recover_s"]
        return 50 + (w0 - 50) * fade, min(CFG["auto_speed_pct"], 20)

    def pilot_command(self, small, n, t_arr):
        """v6: one step of the new pilot per NEW picture. Returns (wheel 0..100, throttle %) for the HUD;
        the exact bytes go out through car.raw."""
        if n != self._pilot_n:
            self._pilot_n = n
            t0 = time.perf_counter()
            try:
                wheel, tb, info = self.pilot.step(small, t_arr)
                self.cam.horizon = float(getattr(self.pilot.eyes, "out_horizon", self.cam.horizon))   # the drawings use the driver's row
            except Exception:
                import traceback
                self._pilot_err += 1
                if self._pilot_err <= 3:
                    print("[pilot] ERROR (car stopped for this frame):", traceback.format_exc())
                wheel, tb, info = 50.0, 0x80, {"state": "ERROR"}
            self.pilot_ms = (time.perf_counter() - t0) * 1000
            self.pinfo = info
            self._auto_cmd = (float(wheel), int(tb))
        wheel, tb = self._auto_cmd
        sb = wheel_to_byte(wheel)
        if self.left_extra and wheel <= 1.0:
            sb = 0x00                         # full left, and beyond what the phone app sends
        self.car.raw = (sb, int(tb))
        return wheel, max(0.0, (tb - 0x80) / 0x7F * 100)

    def feed_old_drawing(self):
        """Give the HUD's edge glow and side 'lasers' what the NEW eyes see."""
        m = self.pilot.map
        if m is None:
            return
        ii, jj = np.nonzero(m.solid)
        ex, ey = m.X0 + (ii + 0.5) * m.RES, m.Y1 - (jj + 0.5) * m.RES
        self.finder.edge_floor = np.stack([ex, ey], 1) if len(ex) else np.zeros((0, 2))
        if len(ex):
            u, v = self.cam.to_image(ex, ey)
            ok = (u >= 0) & (u < 640) & (v >= 0) & (v < 360)
            self.finder.edge_px = (u[ok].astype(int), v[ok].astype(int))
        else:
            self.finder.edge_px = (np.zeros(0, int), np.zeros(0, int))

    def draw_pilot(self, D):
        """On top of the HUD: the dashes the pilot found (yellow), the path it chose (green dots), its floor map."""
        p, F = self.pilot, cv2.FONT_HERSHEY_DUPLEX
        try:
            dp = getattr(p.eyes, "dash_px", None)
            if dp is not None and dp.any():
                big = cv2.resize(dp, (1280, 720), interpolation=cv2.INTER_NEAREST) > 0
                D[big] = (D[big] * 0.35 + np.array([0, 220, 255]) * 0.65).astype(np.uint8)
            racing = self.state in ("AUTO", "RECOVER")
            info = self.pinfo if racing else {}
            plan = info.get("plan")
            if plan is not None and len(plan):
                P = plan[plan[:, 0] > 5.5]
                if len(P):
                    u, v = self.cam.to_image(P[:, 0], P[:, 1])
                    for a, b in zip(u[::2] * 2, v[::2] * 2):
                        if 0 <= a < 1280 and 0 <= b < 720:
                            cv2.circle(D, (int(a), int(b)), 5, (0, 255, 0), -1, cv2.LINE_AA)
                            cv2.circle(D, (int(a), int(b)), 5, (0, 90, 0), 1, cv2.LINE_AA)
            if p.map is not None:
                mp = PILOT.draw_map(p.map, scale=2, plan=plan, pose=info.get("pose"))
                mp = cv2.resize(mp, (238, int(mp.shape[0] * 238 / mp.shape[1])), interpolation=cv2.INTER_NEAREST)
                x1, y1 = 1280 - 12 - mp.shape[1], 196
                D[y1:y1 + mp.shape[0], x1:x1 + mp.shape[1]] = mp
                cv2.rectangle(D, (x1 - 1, y1 - 1), (x1 + mp.shape[1], y1 + mp.shape[0]), (230, 230, 230), 1)
                cv2.putText(D, "what the pilot sees (from above)", (x1, y1 - 6), F, 0.4, (230, 230, 230), 1, cv2.LINE_AA)
            # ---- CAR BATTERY: the car reports nothing (car_replies.csv stayed empty in every run), so this is a CLOCK:
            #      how long the car has been switched on (= sending video) since the user pressed B after charging ----
            x0, y0, x1, y1 = 1030, 94, 1268, 174
            ov = D.copy()
            cv2.rectangle(ov, (x0, y0), (x1, y1), (15, 12, 10), -1)
            cv2.addWeighted(ov, 0.65, D, 0.35, 0, D)
            FULL_S = 15 * 60.0                               # the shop page: about 15 minutes of play per charge
            on = float(self.on_s)
            known = self.charged_at is not None and 0 <= (time.time() - self.charged_at) < 4 * 3600
            left = float(np.clip(1.0 - on / FULL_S, 0.0, 1.0))
            nc = (60, 255, 120) if on < 9 * 60 else ((0, 200, 255) if on < 12 * 60 else (0, 0, 255))
            if not known:
                nc = (180, 180, 180)
            cv2.putText(D, "CAR BATTERY (a clock)", (x0 + 10, y0 + 16), F, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
            bx, by, bw, bh = x0 + 10, y0 + 23, 120, 15
            cv2.rectangle(D, (bx, by), (bx + bw, by + bh), (150, 150, 150), 1)
            cv2.rectangle(D, (bx + bw + 1, by + 5), (bx + bw + 4, by + bh - 5), (150, 150, 150), -1)
            if known and left > 0.02:
                cv2.rectangle(D, (bx + 2, by + 2), (bx + 2 + int((bw - 4) * left), by + bh - 2), nc, -1)
            cv2.putText(D, ("ON %d:%02d" % (int(on) // 60, int(on) % 60)) if known else "?", (bx + bw + 12, by + 13), F, 0.47, nc, 1, cv2.LINE_AA)
            if not known:
                l2, l3 = "press B right after charging", "the car sends no battery level"
            else:
                l2 = "of about 15:00 per charge" if on < 12 * 60 else "CHARGE SOON (about 15:00 per charge)"
                l3 = "B = just charged (car sends no level)"
            cv2.putText(D, l2, (x0 + 10, y0 + 54), F, 0.42, nc, 1, cv2.LINE_AA)
            cv2.putText(D, l3, (x0 + 10, y0 + 71), F, 0.38, (180, 180, 180), 1, cv2.LINE_AA)
            if racing and info:
                txt = "speed %2.0f cm/s (from the dashes)   throttle %d %%  (set %d %%, + and - change it)   dashes in the row: %d   pilot %2.0f ms" % (
                    info.get("v", 0) or 0, round((int(self._auto_cmd[1]) - 0x80) / 0x7F * 100), round((p.cfg["cruise_byte"] - 0x80) / 0x7F * 100),
                    info.get("n_row", 0), self.pilot_ms)
                if info.get("state") == "GO" and not info.get("rolling") and info.get("pushes", 0) >= 3:
                    txt = "IT SEES THE LINE BUT DOES NOT ROLL (%d pushes): charge the car, or press + a few times.   throttle %d %%" % (
                        info.get("pushes", 0), round((int(self._auto_cmd[1]) - 0x80) / 0x7F * 100))
                ov = D.copy()
                cv2.rectangle(ov, (290, 212), (990, 238), (15, 12, 10), -1)
                cv2.addWeighted(ov, 0.6, D, 0.4, 0, D)
                cv2.putText(D, txt, (300, 230), F, 0.45, (60, 255, 120), 1, cv2.LINE_AA)
                if info.get("no_power"):
                    ov = D.copy()
                    cv2.rectangle(ov, (190, 290), (1090, 400), (0, 0, 160), -1)
                    cv2.addWeighted(ov, 0.8, D, 0.2, 0, D)
                    cv2.putText(D, "THE CAR HAS NO POWER", (300, 335), F, 1.3, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.putText(D, "throttle is at %d%% and it does not roll. Battery empty? Charge it 30 min, then G again."
                                % round((self._auto_cmd[1] - 0x80) / 0x7F * 100), (215, 378), F, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        except Exception as e:                                 # drawing must never stop the car loop
            cv2.putText(D, "overlay error: %r" % (e,), (300, 230), F, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
        return D

    def test_command(self, now):
        name, t0 = self.test
        el = now - t0
        if name == "steering":
            seq = [(1.0, 0), (1.0, 50), (1.0, 100), (0.5, 50)]
            acc = 0
            for d, w in seq:
                acc += d
                if el < acc:
                    self.test_msg = f"steering sweep: wheel {w:.0f}% = {wheel_to_deg(w):+.0f} deg (car lifted!)"
                    return w, 0
            self.test = None; self.test_msg = "steering done - did it go LEFT first? if not, swap steer_left/right"
            return 50, 0
        if name == "throttle":
            if el < 0.5:
                self.test_msg = f"throttle {CFG['test_throttle_pct']}% for 0.5 s"
                return 50, CFG["test_throttle_pct"]
            if el < 2.0:
                self.test_msg = "coasting"
                return 50, 0
            self.test = None; self.test_msg = "throttle test done"
            return 50, 0
        if name == "watchdog":
            if el < 0.6:
                self.test_msg = "driving slowly..."
                return 50, 20
            if el < 2.0:
                self.video.paused = True
                self.test_msg = "video 'stopped' - the car must STOP by itself"
                return 50, 20
            self.video.paused = False
            self.test = None
            self.test_msg = "watchdog done - did the car stop while the video was frozen?"
            return 50, 0
        if name == "video":
            if el < 5:
                self.test_msg = "measuring video for 5 s..."
                return 50, 0
            g = np.array(self.gaps[-200:]) if self.gaps else np.array([0.0])
            self.test = None
            self.test_msg = f"video: {1/max(np.median(g),1e-3):.1f} fps, biggest gap {1000*g.max():.0f} ms"
            return 50, 0
        if name == "streams":
            if not hasattr(self, "_probe"):
                self._probe = {"done": False, "res": []}
                def probe():
                    base = CFG["rtsp"].rsplit("/", 1)[0]
                    for tail in ("ch00_0", "ch01_0", "ch01_1", "ch00_2", "ch02_1"):
                        c = cv2.VideoCapture(base + "/" + tail, cv2.CAP_FFMPEG)
                        t0 = time.time(); n = 0; size = None
                        while time.time() - t0 < 3:
                            ok, f = c.read()
                            if not ok:
                                break
                            n += 1; size = f.shape[1::-1]
                        c.release()
                        self._probe["res"].append(f"{tail}: " + (f"{size[0]}x{size[1]} {n/3:.0f}fps" if size else "none"))
                    self._probe["done"] = True
                threading.Thread(target=probe, daemon=True).start()
            if not self._probe["done"]:
                self.test_msg = "trying other streams (15 s)... " + "  ".join(self._probe["res"])
                return 50, 0
            self.test = None
            self.test_msg = "streams: " + "  ".join(self._probe["res"]) + "  (main: ch00_1)"
            del self._probe
            return 50, 0
        if name == "cmdrate":
            CFG["cmd_hz"] = 50 if CFG["cmd_hz"] == 20 else 20
            self.test = None
            self.test_msg = f"commands now {CFG['cmd_hz']} per second - drive in M and feel the difference"
            return 50, 0
        if name == "line":
            if el < 15:
                self.test_msg = "showing the found centre line (yellow) for 15 s"
                return 50, 0
            self.test = None; self.test_msg = "line test done"
            return 50, 0
        return 50, 0

    # ---------------- drawing ----------------
    def draw_game(self, frame, target, w, s, age_ms):
        """The race screen, video-game style (us, 21 Dec: the old look, cleaned up - no boxes).
        Full camera picture; on the road: the dashed line it follows (yellow), the path the car will drive with its
        steering now (green ribbon), its target (cyan ring). Top: race clock and laps. Bottom left: steering wheel.
        Bottom right: speedometer. One message line at the bottom. Warnings only when something is wrong."""
        now = time.perf_counter()
        D = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_LINEAR)
        D = cv2.addWeighted(D, 0.82, np.zeros_like(D), 0.18, 0)
        cam = self.cam
        k = 1280 / cam.w
        deg = wheel_to_deg(w)
        F = cv2.FONT_HERSHEY_DUPLEX

        def to_px(P):
            u, v = cam.to_image(P[:, 0], P[:, 1])
            return np.stack([u * k, v * k], 1)

        def txt(t, org, scale, col, th=2, center=False):
            (tw, tht), _ = cv2.getTextSize(t, F, scale, th)
            x, y = (org[0] - tw // 2, org[1]) if center else org
            cv2.putText(D, t, (x + 2, y + 2), F, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
            cv2.putText(D, t, (x, y), F, scale, col, th, cv2.LINE_AA)

        def disc(cx, cy, r):                                  # soft dark circle behind a dial, no box
            ov = D.copy()
            cv2.circle(ov, (cx, cy), r, (10, 10, 10), -1, cv2.LINE_AA)
            cv2.addWeighted(ov, 0.45, D, 0.55, 0, D)

        # --- the dashes the driver follows ---
        dp = getattr(self.pilot.eyes, "dash_px", None)
        if dp is not None and dp.any():
            big = cv2.resize(dp, (1280, 720), interpolation=cv2.INTER_NEAREST) > 0
            D[big] = (D[big] * 0.3 + np.array([0, 230, 255]) * 0.7).astype(np.uint8)
        chain = np.array(getattr(self.pilot.eyes, "chain", []) or [], float)
        if len(chain) >= 2:
            cv2.polylines(D, [to_px(chain).astype(np.int32)], False, (0, 230, 255), 3, cv2.LINE_AA)
        # --- the path the car WILL drive with this steering (ribbon as wide as the car) ---
        kap = float(np.interp(w, [q[0] for q in self.pilot.cfg["steer_map"]], [q[1] for q in self.pilot.cfg["steer_map"]]))
        sarc = np.linspace(5.5, 30.0, 40)
        if abs(kap) < 1e-4:
            cx_, cy_, th = sarc, np.zeros_like(sarc), np.zeros_like(sarc)
        else:
            th = sarc * kap
            cx_, cy_ = np.sin(th) / kap, (1 - np.cos(th)) / kap
        nx, ny, hw = -np.sin(th), np.cos(th), 1.6
        lf = np.stack([cx_ + nx * hw, cy_ + ny * hw], 1)
        rt = np.stack([cx_ - nx * hw, cy_ - ny * hw], 1)
        ok = (cx_ > 5.0) & (np.abs(th) < np.radians(75))
        if ok.sum() >= 2:
            poly = np.vstack([to_px(lf[ok]), to_px(rt[ok])[::-1]]).astype(np.int32)
            ov = D.copy()
            cv2.fillPoly(ov, [poly], (60, 255, 120))
            D = cv2.addWeighted(ov, 0.30, D, 0.70, 0)
            for side in (lf, rt):
                cv2.polylines(D, [to_px(side[ok]).astype(np.int32)], False, (60, 255, 120), 2, cv2.LINE_AA)
        # --- its target ---
        if target is not None and self.state in ("AUTO", "RECOVER"):
            tp = to_px(np.array([[float(target[0]), float(target[1])]]))[0].astype(int)
            if 0 <= tp[0] < 1280 and 0 <= tp[1] < 720:
                cv2.circle(D, tuple(tp), 16, (255, 230, 0), 3, cv2.LINE_AA)
                cv2.circle(D, tuple(tp), 5, (255, 230, 0), -1, cv2.LINE_AA)

        # --- top left: state ---
        st = "TEST" if (self.test or self.auto) else self.state
        if not self.car.allow and st in ("AUTO", "MANUAL"):
            st = "STOP"
        names = {"IDLE": ("READY" if len(chain) >= 3 else "NO LINE", (60, 255, 120) if len(chain) >= 3 else (0, 200, 255)),
                 "MANUAL": ("BY HAND", (255, 200, 0)), "AUTO": ("RACING", (60, 255, 120)), "RECOVER": ("RACING", (0, 165, 255)),
                 "STOP": ("STOPPED", (0, 0, 255)), "TEST": ("TEST", (255, 0, 255))}
        nm, col = names.get(st, (st, (200, 200, 200)))
        txt(nm, (30, 58), 1.3, col, 3)
        if self.rec is not None and int(now * 2) % 2 == 0:
            cv2.circle(D, (30 + cv2.getTextSize(nm, F, 1.3, 3)[0][0] + 22, 45), 9, (0, 0, 255), -1, cv2.LINE_AA)
        # --- top centre: race clock ---
        if self.race_t0 is not None:
            left = max(0.0, 60.0 - (now - self.race_t0))
            txt(f"{int(left // 60)}:{left % 60:04.1f}", (640, 70), 2.0, (255, 255, 255) if left > 10 else (0, 0, 255), 4, True)
            best = min(self.lap_times) if self.lap_times else None
            txt(f"LAP {self.laps}" + (f"   BEST {best:.1f} s" if best else "") + (f"   PUT-BACKS {self.putbacks}" if self.putbacks else ""),
                (640, 104), 0.7, (255, 220, 120), 2, True)
        else:
            txt("1:00.0", (640, 70), 2.0, (170, 170, 170), 4, True)
        # --- top right: only what is wrong ---
        warn = []
        rl = self.resp["last"]
        if rl is not None and rl >= 0.6:
            warn.append("CAR ANSWERS %.1f s LATE" % rl)
        if not self.car.allow and self.state in ("AUTO", "MANUAL"):
            warn.append("NO FRESH PICTURE - CAR STOPPED")
        # REAL (21 Dec 23:24): with a weak battery 0xA8 gave 5 cm/s and full lock did not turn the car. Say it on the screen.
        weak = (self.state == "AUTO" and self.car.raw is not None and self.car.raw[1] >= 0xA2 and self.speed.v < 8.0)
        self._weak_t0 = (getattr(self, "_weak_t0", None) or now) if weak else None
        if self._weak_t0 is not None and now - self._weak_t0 > 2.0:
            self._weak_show = now
        if now - getattr(self, "_weak_show", -99.0) < 6.0:
            warn.append("CAR IS WEAK - CHARGE IT")
        for i, wtxt in enumerate(warn):
            (tw, _), _ = cv2.getTextSize(wtxt, F, 0.7, 2)
            txt(wtxt, (1250 - tw, 50 + 34 * i), 0.7, (60, 60, 255), 2)
        if rl is not None and rl < 0.6:
            (tw, _), _ = cv2.getTextSize("delay %.2f s" % rl, F, 0.6, 1)
            txt("delay %.2f s" % rl, (1250 - tw, 50), 0.6, (180, 255, 180), 1)
        if not self.video.is_file and age_ms > 1500:
            txt("NO VIDEO FROM THE CAR", (640, 330), 1.6, (60, 60, 255), 4, True)
            txt("car on?  laptop on the car's WiFi?  it reconnects by itself", (640, 380), 0.7, (255, 255, 255), 2, True)

        # --- bottom left: steering wheel ---
        cx, cy, R = 140, 600, 92
        disc(cx, cy, R + 22)
        mx = CFG["max_steer_deg"]
        cv2.ellipse(D, (cx, cy), (R + 10, R + 10), 0, 210, 330, (90, 90, 90), 6, cv2.LINE_AA)
        a_end = 270 - 60 * np.clip(deg / mx, -1, 1)
        cv2.ellipse(D, (cx, cy), (R + 10, R + 10), 0, min(270, a_end), max(270, a_end), (60, 255, 120), 6, cv2.LINE_AA)
        rot = -deg * 4.0
        def rp(r, a):
            t = np.radians(a + rot)
            return (int(cx + r * np.sin(t)), int(cy - r * np.cos(t)))
        cv2.circle(D, (cx, cy), R - 8, (225, 225, 225), 9, cv2.LINE_AA)
        for a in (-100, 100, 180):
            cv2.line(D, rp(18, a), rp(R - 12, a), (225, 225, 225), 7, cv2.LINE_AA)
        cv2.circle(D, (cx, cy), 20, (40, 40, 40), -1, cv2.LINE_AA)
        cv2.line(D, rp(R - 22, 0), rp(R - 2, 0), (0, 0, 255), 6, cv2.LINE_AA)
        side = "LEFT" if deg > 0.5 else "RIGHT" if deg < -0.5 else "STRAIGHT"
        txt(side, (cx, cy - R - 26), 0.6, (60, 255, 120), 2, True)

        # --- bottom right: speedometer ---
        cx, cy, R = 1140, 600, 100
        disc(cx, cy, R + 16)
        frac = float(np.clip(self.speed.v / CFG["v_max_cm_s"], 0, 1))
        a0, a1 = 135, 405
        for i in range(61):
            f = i / 60
            t = np.radians(a0 + (a1 - a0) * f)
            c_ = (0, int(255 * (1 - f)), int(255 * min(1, 2 * f))) if f <= frac else (70, 70, 70)
            cv2.line(D, (int(cx + (R - 4) * np.cos(t)), int(cy + (R - 4) * np.sin(t))),
                     (int(cx + (R - 18) * np.cos(t)), int(cy + (R - 18) * np.sin(t))), c_, 3, cv2.LINE_AA)
        t = np.radians(a0 + (a1 - a0) * frac)
        cv2.line(D, (cx, cy), (int(cx + (R - 12) * np.cos(t)), int(cy + (R - 12) * np.sin(t))), (0, 60, 255), 4, cv2.LINE_AA)
        cv2.circle(D, (cx, cy), 9, (0, 60, 255), -1, cv2.LINE_AA)
        sp_known = self.state in ("AUTO", "RECOVER") or (now - self._sp_ok) < 0.6
        txt(f"{self.speed.v:.0f}" if sp_known else "?", (cx, cy + 62), 1.3, (255, 255, 255), 3, True)
        txt("cm/s", (cx, cy + 86), 0.5, (200, 200, 200), 1, True)
        thr = int(round((self.car.raw[1] - 0x80) / 0x7F * 100)) if self.car.raw is not None else int(round(s))
        txt(f"THROTTLE {thr}%", (cx, cy - R - 26), 0.55, (0, 200, 255), 1, True)

        # --- bottom centre: one message line ---
        msg = self.test_msg
        if not msg:
            if self.state == "IDLE":
                msg = "G = RACE     W A S D = drive by hand     SPACE = stop" if len(chain) >= 3 else "PUT THE CAR ON THE DASHED LINE"
        if msg:
            txt(msg[:90], (640, 700), 0.75 if len(msg) <= 60 else 0.55, (255, 255, 255), 2, True)
        return D

    def draw(self, frame, pts, target, w, s, age_ms, loop_ms):
        """RACE HUD 1280x720, game style: the camera fills the screen; on the road: the centre line,
        the edges, the side "lasers", the path the car WILL drive with its steering right now (green
        ribbon) and the path it WANTS (thin cyan arc to its target). Bottom left: steering wheel with
        the angle arc. Bottom right: speedometer that turns red as it gets faster. Top: race clock."""
        now = time.perf_counter()
        D = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
        D = cv2.addWeighted(D, 0.85, np.zeros_like(D), 0.15, 0)          # a little darker: HUD pops
        k = 1280 / self.cam.w
        cam = self.cam
        deg = wheel_to_deg(w)

        def to_px(P):
            u, v = cam.to_image(P[:, 0], P[:, 1])
            return np.stack([u * k, v * k], 1)

        # --- road edges (pink glow) ---
        ex, ey = self.finder.edge_px
        if len(ex):
            m = np.zeros(D.shape[:2], np.uint8)
            m[np.clip((ey * k).astype(int), 0, 719), np.clip((ex * k).astype(int), 0, 1279)] = 255
            m = cv2.dilate(m, np.ones((7, 7), np.uint8))
            glow = cv2.GaussianBlur(m, (21, 21), 0)
            D[glow > 40] = (D[glow > 40] * 0.4 + np.array([255, 60, 255]) * 0.6).astype(np.uint8)
            D[m > 0] = (255, 80, 255)
        # --- centre line (yellow) ---
        if len(pts) >= 2:
            cv2.polylines(D, [to_px(pts).astype(np.int32)], False, (0, 220, 255), 3, cv2.LINE_AA)
        # --- the path the car WILL drive with this steering: a ribbon as wide as the car ---
        L = 3.8
        kap = np.tan(np.radians(deg)) / L
        reach = 1.3 * getattr(self, 'look', 20.0) if self.state in ("AUTO", "RECOVER") else 25.0
        sarc = np.linspace(5.5, max(reach, 8.0), 40)
        if abs(kap) < 1e-4:
            cx_, cy_ = sarc, np.zeros_like(sarc)
            th = np.zeros_like(sarc)
        else:
            th = sarc * kap
            cx_, cy_ = np.sin(th) / kap, (1 - np.cos(th)) / kap
        nx, ny = -np.sin(th), np.cos(th)
        hw = 1.6
        left = np.stack([cx_ + nx * hw, cy_ + ny * hw], 1)
        right = np.stack([cx_ - nx * hw, cy_ - ny * hw], 1)
        ok = (cx_ > 5.0) & (np.abs(th) < np.radians(75))          # the visible part, before it curls away
        if ok.sum() >= 2:
            poly = np.vstack([to_px(left[ok]), to_px(right[ok])[::-1]]).astype(np.int32)
            ov = D.copy()
            cv2.fillPoly(ov, [poly], (60, 255, 120))
            D = cv2.addWeighted(ov, 0.28, D, 0.72, 0)
            cv2.polylines(D, [to_px(left[ok]).astype(np.int32)], False, (60, 255, 120), 2, cv2.LINE_AA)
            cv2.polylines(D, [to_px(right[ok]).astype(np.int32)], False, (60, 255, 120), 2, cv2.LINE_AA)
        # --- the path it WANTS: the arc that reaches its target (only when driving itself) ---
        if target is not None:
            tx, ty = float(target[0]), float(target[1])
            kk = 2 * ty / max(tx * tx + ty * ty, 1e-6)
            ss = np.linspace(5.5, np.hypot(tx, ty) * 1.05, 30)
            if abs(kk) < 1e-4:
                wx, wy = ss, np.zeros_like(ss)
            else:
                wx, wy = np.sin(ss * kk) / kk, (1 - np.cos(ss * kk)) / kk
            wp = to_px(np.stack([wx, wy], 1)[wx > 5.0]).astype(np.int32)
            for i in range(0, len(wp) - 1, 2):                               # dashed cyan
                cv2.line(D, tuple(wp[i]), tuple(wp[i + 1]), (255, 230, 0), 3, cv2.LINE_AA)
            tp = to_px(np.array([[tx, ty]]))[0].astype(int)
            cv2.circle(D, tuple(tp), 14, (255, 230, 0), 2, cv2.LINE_AA)
            cv2.circle(D, tuple(tp), 4, (255, 230, 0), -1, cv2.LINE_AA)
            cv2.putText(D, "TARGET", (tp[0] + 18, tp[1] + 5), cv2.FONT_HERSHEY_DUPLEX, 0.55, (255, 230, 0), 1, cv2.LINE_AA)
        # --- lasers: left and right (sideways, at the nearest road the camera sees) + straight ahead ---
        self.gap_l = self.gap_r = self.gap_f = None
        ef = self.finder.edge_floor
        xs0 = 7.0
        if len(ef):
            band = ef[np.abs(ef[:, 0] - xs0) < 1.5]
            if len(band):
                lft, rgt = band[band[:, 1] > 0, 1], band[band[:, 1] < 0, 1]
                self.gap_l = float(lft.min()) if len(lft) else None
                self.gap_r = float(-rgt.max()) if len(rgt) else None
            ahead = ef[(np.abs(ef[:, 1]) < 1.6) & (ef[:, 0] > 5.5)]
            if len(ahead):
                self.gap_f = float(ahead[:, 0].min())
        b0 = to_px(np.array([[xs0, 0.0]]))[0].astype(int)
        for g, sg in ((self.gap_l, 1), (self.gap_r, -1)):
            if g is not None:
                pe = to_px(np.array([[xs0, sg * g]]))[0].astype(int)
                c = (0, 255, 0) if g > 2.5 else (0, 200, 255) if g > 1.2 else (0, 0, 255)
                cv2.line(D, tuple(b0), tuple(pe), c, 2, cv2.LINE_AA)
                cv2.circle(D, tuple(pe), 5, c, -1, cv2.LINE_AA)
                cv2.putText(D, f"{g:.1f}", (pe[0] - 20 if sg < 0 else pe[0] - 30, pe[1] - 12), cv2.FONT_HERSHEY_DUPLEX, 0.7, c, 1, cv2.LINE_AA)
        if self.gap_f is not None:
            pe = to_px(np.array([[self.gap_f, 0.0]]))[0].astype(int)
            c = (0, 255, 0) if self.gap_f > 20 else (0, 200, 255) if self.gap_f > 10 else (0, 0, 255)
            cv2.line(D, tuple(b0), tuple(pe), c, 2, cv2.LINE_AA)
            cv2.circle(D, tuple(pe), 6, c, -1, cv2.LINE_AA)
            cv2.putText(D, f"WALL {self.gap_f:.0f} cm", (pe[0] + 10, pe[1] - 6), cv2.FONT_HERSHEY_DUPLEX, 0.6, c, 1, cv2.LINE_AA)

        F = cv2.FONT_HERSHEY_DUPLEX
        def panel(x1, y1, x2, y2, a=0.55):
            ov = D.copy()
            cv2.rectangle(ov, (x1, y1), (x2, y2), (15, 12, 10), -1)
            cv2.addWeighted(ov, a, D, 1 - a, 0, D)
            cv2.rectangle(D, (x1, y1), (x2, y2), (255, 200, 0), 1, cv2.LINE_AA)

        # --- top bar: state + race clock + lap ---
        colors = {"IDLE": (170, 170, 170), "MANUAL": (255, 200, 0), "AUTO": (60, 255, 120), "RECOVER": (0, 165, 255),
                  "STOP": (0, 0, 255), "TEST": (255, 0, 255)}
        st = "TEST" if (self.test or self.auto) else self.state
        if not self.car.allow:
            st = "STOP"
        panel(14, 12, 300, 62)
        cv2.putText(D, st, (28, 50), F, 1.2, colors.get(st, (0, 0, 255)), 2, cv2.LINE_AA)
        if self.rec is not None and int(now * 2) % 2 == 0:
            cv2.circle(D, (280, 37), 9, (0, 0, 255), -1, cv2.LINE_AA)
        panel(470, 12, 810, 92)
        if self.race_t0 is not None:
            el = now - self.race_t0
            left = max(0.0, 60.0 - el)
            c = (255, 255, 255) if left > 10 else (0, 0, 255)
            cv2.putText(D, f"{int(left // 60)}:{left % 60:04.1f}", (560, 62), F, 1.5, c, 2, cv2.LINE_AA)
            best = min(self.lap_times) if self.lap_times else None
            cv2.putText(D, f"LAP {self.laps}   BEST {best:.1f}s" if best else f"LAP {self.laps}", (520, 84), F, 0.55, (255, 200, 0), 1, cv2.LINE_AA)
        else:
            cv2.putText(D, "1:00.0", (560, 62), F, 1.5, (120, 120, 120), 2, cv2.LINE_AA)
            cv2.putText(D, "press G to race", (575, 84), F, 0.55, (160, 160, 160), 1, cv2.LINE_AA)
        if self.putbacks:
            cv2.putText(D, f"PUT-BACKS {self.putbacks}", (830, 50), F, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        # --- top right: link status ---
        fps = 1.0 / np.mean(self.gaps[-30:]) if len(self.gaps) >= 5 else 0.0
        panel(1050, 12, 1266, 92)
        def dot(y, okc, txt):
            cv2.circle(D, (1068, y - 5), 6, okc, -1, cv2.LINE_AA)
            cv2.putText(D, txt, (1082, y), F, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        dot(34, (0, 255, 0) if fps > 15 else (0, 200, 255) if fps > 5 else (0, 0, 255), f"VIDEO {fps:4.1f} fps")
        rl = self.resp["last"]
        dot(56, (160, 160, 160) if rl is None else ((0, 255, 0) if rl < 0.5 else (0, 0, 255)),
            "CAR ANSWERS IN ?" if rl is None else "CAR ANSWERS IN %.2f s" % rl)
        dot(78, (0, 255, 0) if self.car.allow else (0, 0, 255), "LINK OK" if self.car.allow else "NO FRESH PICTURE: CAR STOPPED")
        if not self.video.is_file and age_ms > 1500:           # the video froze: say it so it cannot be missed
            ov = D.copy()
            cv2.rectangle(ov, (160, 250), (1120, 400), (0, 0, 150), -1)
            cv2.addWeighted(ov, 0.85, D, 0.15, 0, D)
            cv2.putText(D, "NO VIDEO FROM THE CAR for %d s" % int(age_ms / 1000), (200, 312), F, 1.5, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(D, "The app is connecting again by itself. Car switched on? Laptop on the car's WiFi?", (200, 366), F, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
        elif not self.video.is_file and not self.video.one_thread and self.video.dec_threads:
            cv2.putText(D, "OLD OpenCV: the picture arrives late (decoder threads %d). Run 'pip install -U opencv-python'." % int(self.video.dec_threads),
                        (300, 262), F, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
        if self.test_msg:
            panel(14, 176, 1024, 206, 0.65)             # the right column belongs to the battery panel and the pilot's map
            cv2.putText(D, self.test_msg[:112], (28, 198), F, 0.6 if len(self.test_msg) <= 84 else 0.47, (255, 255, 255), 1, cv2.LINE_AA)

        # --- bottom left: steering wheel + angle arc ---
        cx, cy, R = 150, 600, 92
        panel(28, 470, 272, 708, 0.35)
        mx = CFG["max_steer_deg"]
        cv2.ellipse(D, (cx, cy), (R + 10, R + 10), 0, 180 + 90 - 60, 180 + 90 + 60, (90, 90, 90), 6, cv2.LINE_AA)   # range
        a_end = 270 - 60 * np.clip(deg / mx, -1, 1)
        cv2.ellipse(D, (cx, cy), (R + 10, R + 10), 0, min(270, a_end), max(270, a_end), (60, 255, 120), 6, cv2.LINE_AA)
        rot = -deg * 4.0                                                   # wheel turns 4x the road angle
        def rp(r, a):
            t = np.radians(a + rot)
            return (int(cx + r * np.sin(t)), int(cy - r * np.cos(t)))
        cv2.circle(D, (cx, cy), R - 8, (220, 220, 220), 9, cv2.LINE_AA)
        for a in (-100, 100, 180):
            cv2.line(D, rp(18, a), rp(R - 12, a), (220, 220, 220), 7, cv2.LINE_AA)
        cv2.circle(D, (cx, cy), 20, (40, 40, 40), -1, cv2.LINE_AA)
        cv2.line(D, rp(R - 22, 0), rp(R - 2, 0), (0, 0, 255), 6, cv2.LINE_AA)      # top marker
        side = "LEFT" if deg > 0.5 else "RIGHT" if deg < -0.5 else "STRAIGHT"
        cv2.putText(D, "STEER", (40, 494), F, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(D, f"{abs(deg):4.1f} deg {side}", (110, 494), F, 0.55, (60, 255, 120), 1, cv2.LINE_AA)

        # --- bottom right: speedometer, redder when faster ---
        cx, cy, R = 1130, 600, 100
        panel(1008, 470, 1252, 708, 0.35)
        kmh = self.speed.v * 0.036
        vmax_kmh = CFG["v_max_cm_s"] * 0.036
        frac = float(np.clip(self.speed.v / CFG["v_max_cm_s"], 0, 1))
        a0, a1 = 135, 405                                                  # 270 deg sweep
        for i in range(0, 61):
            f = i / 60
            a = a0 + (a1 - a0) * f
            col = (0, int(255 * (1 - f)), int(255 * min(1, 2 * f))) if f <= frac else (70, 70, 70)
            t = np.radians(a)
            p1 = (int(cx + (R - 4) * np.cos(t)), int(cy + (R - 4) * np.sin(t)))
            p2 = (int(cx + (R - 18) * np.cos(t)), int(cy + (R - 18) * np.sin(t)))
            cv2.line(D, p1, p2, col, 3, cv2.LINE_AA)
        for i in range(0, 7):
            f = i / 6
            t = np.radians(a0 + (a1 - a0) * f)
            cv2.putText(D, f"{vmax_kmh * f:.1f}", (int(cx + (R - 38) * np.cos(t)) - 14, int(cy + (R - 38) * np.sin(t)) + 5),
                        F, 0.38, (180, 180, 180), 1, cv2.LINE_AA)
        t = np.radians(a0 + (a1 - a0) * frac)
        cv2.line(D, (cx, cy), (int(cx + (R - 10) * np.cos(t)), int(cy + (R - 10) * np.sin(t))), (0, 60, 255), 4, cv2.LINE_AA)
        cv2.circle(D, (cx, cy), 9, (0, 60, 255), -1, cv2.LINE_AA)
        hot = (0, int(255 * (1 - frac)), int(255 * min(1, 2 * frac)))
        sp_known = self.state in ("AUTO", "RECOVER") or (time.perf_counter() - self._sp_ok) < 0.6
        cv2.putText(D, f"{kmh:3.1f}" if sp_known else "  ?", (cx - 40, cy + 58), F, 1.2, hot if sp_known else (170, 170, 170), 2, cv2.LINE_AA)
        cv2.putText(D, "km/h", (cx - 20, cy + 78), F, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(D, (f"SPEED  {self.speed.v:3.0f} cm/s (measured)" if sp_known else "SPEED  ?  (no dashes in view)"), (1022, 494), F, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        # throttle bar inside the speedo panel
        cv2.rectangle(D, (1236, 690), (1244, 520), (60, 60, 60), -1)
        cv2.rectangle(D, (1236, 690), (1244, int(690 - 170 * np.clip(s / 100, 0, 1))), (0, 200, 255), -1)
        cv2.putText(D, f"THR {s:3.0f}%", (1150, 700), F, 0.45, (0, 200, 255), 1, cv2.LINE_AA)

        # --- bottom middle: road readout + small history ---
        panel(290, 100, 990, 168, 0.5)            # road readout at the TOP: the near road stays visible
        if len(pts) >= 2:
            yy = float(np.interp(10.0, pts[:, 0], pts[:, 1])) if pts[0, 0] <= 10 <= pts[-1, 0] else float(pts[0, 1])
            road = f"LINE {abs(yy):3.1f} cm {'L' if yy > 0 else 'R'}   seen {pts[-1, 0]:2.0f} cm"
            rc = (0, 220, 255)
        else:
            st_ = self.pinfo.get("state", "") if self.state in ("AUTO", "RECOVER") else ""
            if st_:
                road = "PILOT %s   dashes in the row: %s" % ({"GO": "DRIVING", "HOLD": "KEEPS TURNING - looking for the line", "LOST": "NO DASHED LINE - STANDING"}.get(st_, st_), self.pinfo.get("n_row", 0))
                rc = (0, 220, 255) if st_ == "GO" else (0, 0, 255)
            else:
                road, rc = "eyes only - press G to race", (200, 200, 200)
        gl = f"{self.gap_l:3.1f}" if self.gap_l is not None else " - "
        gr = f"{self.gap_r:3.1f}" if self.gap_r is not None else " - "
        cv2.putText(D, road, (305, 124), F, 0.55, rc, 1, cv2.LINE_AA)
        gf = f"{self.gap_f:2.0f}" if self.gap_f is not None else " -"
        cv2.putText(D, f"EDGE  L {gl}  R {gr}  AHEAD {gf} cm", (620, 124), F, 0.55, (255, 80, 255), 1, cv2.LINE_AA)
        self.hist.append((now, deg, s, min(age_ms, 500.0), len(pts) >= 2 or self.state not in ("AUTO", "RECOVER") or self.pinfo.get("state") == "GO"))
        while self.hist and now - self.hist[0][0] > 10:
            self.hist.popleft()
        h = np.array(list(self.hist))
        if len(h) >= 2:
            xs = (980 - (now - h[:, 0]) * 68).astype(np.int32)
            for vals, lo, hi, c in ((h[:, 1], -mx, mx, (60, 255, 120)), (h[:, 2], 0, 100, (0, 200, 255))):
                ys = (162 - (np.clip(vals, lo, hi) - lo) / (hi - lo) * 30).astype(np.int32)
                cv2.polylines(D, [np.stack([xs, ys], 1)], False, c, 2, cv2.LINE_AA)
            for xx in xs[h[:, 4] < 0.5]:
                cv2.line(D, (int(xx), 163), (int(xx), 167), (0, 0, 255), 2)
        # legend for the road drawing (small, top left under the state)
        legend = [("green = where it WILL go", (60, 255, 120)), ("green dots = the dashed row it follows", (0, 255, 0)),
                  ("yellow = the dashes it sees", (0, 220, 255)), ("green ring = the point it aims at", (255, 80, 255))]
        for i, (t_, c_) in enumerate(legend):
            cv2.putText(D, t_, (18, 232 + 20 * i), F, 0.45, c_, 1, cv2.LINE_AA)
        cv2.putText(D, "G race   SPACE stop   hold W A S D = drive by hand   +/- throttle   L lap   P put-back   B charged   T tests   Q quit",
                    (250, 712), F, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
        return D

    # ---------------- main loop ----------------
    def run(self, script=None):
        """script: list of (seconds, key) to press without a window (self-test)."""
        headless = script is not None
        if not headless:
            cv2.namedWindow("Race", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Race", 1280, 720)
            try:
                cv2.setWindowProperty("Race", cv2.WND_PROP_TOPMOST, 1)   # don't open hidden behind the console
            except Exception:
                pass
        menu = False
        t_start = time.perf_counter()
        script = list(script or [])
        while True:
            t_loop = time.perf_counter()
            frame, n, t_arr = self.video.get()
            now = time.perf_counter()
            if frame is None:
                blank = np.zeros((360, 640, 3), np.uint8)
                cv2.putText(blank, "waiting for video... (laptop on the car's WiFi? car on?)", (20, 180), 0, 0.6, (255, 255, 255), 1)
                if self.hud is not None:
                    blank = self.hud.draw(np.zeros((720, 1280, 3), np.uint8), dict(mode="NO_VIDEO", age_ms=None, fps=0,
                                          message="Waiting for the car's video", pill_override=("WAITING FOR THE CAR'S VIDEO", "car switched ON?   laptop on the car's WiFi?")))
                if headless:
                    time.sleep(0.03)
                    if time.perf_counter() - t_start > 20:
                        break
                    continue
                cv2.imshow("Race", blank)
                if self.read_key(30) in (ord("q"), ord("Q"), 27):
                    break
                continue
            if n == self.last_n and not menu:
                # no new frame yet: keep the heartbeat going, handle keys, don't re-process the old picture
                self.hand_tick(now)
                key = 255
                if headless:
                    time.sleep(0.003)
                    if script and time.perf_counter() - t_start >= script[0][0]:
                        key = norm_key(ord(script.pop(0)[1]))
                else:
                    key = self.read_key(2)
                if key == 255:
                    if (self.state in ("IDLE", "STOP") and not menu and self.auto is None and not self.test
                            and not self._hand_block and self.keys.api_ok and self.keys.any(now)):
                        self.enter_hand(now)                 # a drive key is down: by hand, without waiting for a key message
                    continue
                self._pending_key = key
            else:
                self._pending_key = None
            if n != self.last_n:
                if self.last_n >= 0:
                    self.gaps.append(now - getattr(self, "_t_prev", now))
                    self.on_s += min(max(now - getattr(self, "_t_prev", now), 0.0), 0.5)     # live video = the car is ON
                    if self.on_s - self._on_saved > 10.0:
                        self._on_saved = self.on_s
                        try:
                            (HERE / "car_on_time.txt").write_text("%.1f %.1f" % (self.charged_at or 0.0, self.on_s))
                        except Exception:
                            pass
                self._t_prev = now
                self.last_n = n
            age = now - t_arr
            small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
            if self._h_meas is not None and n != self._h_meas.get("n"):
                self._h_meas["n"] = n
                r_ = edge_row(small)
                if r_ is not None:
                    self._h_meas["rows"].append(r_)
                if now - self._h_meas["t0"] >= 2.0:
                    rows_ = self._h_meas["rows"]; self._h_meas = None
                    if len(rows_) >= 8 and np.ptp(rows_) <= 8:
                        edge = float(np.median(rows_))
                        hz = edge - self.pilot.cam.height_cm * self.pilot.cam.f / H_TEST_CM
                        if 185.0 <= hz <= 225.0:
                            self.pilot.eyes.set_horizon(hz)
                            try:
                                (HERE / "horizon.txt").write_text("%.1f" % hz)
                            except Exception:
                                pass
                            self._h_row, self._h_show = edge, now + 8.0
                            self.test_msg = "CAMERA ROW = %.0f (was %s). The green line must sit on the edge. Saved - kept next time." % (hz, "195")
                        else:
                            self.test_msg = "H: found an edge at row %.0f, that gives row %.0f - not believable. Camera exactly at the end of the 15 cm ruler, ruler touching the laptop edge - try again." % (edge, hz)
                    else:
                        self.test_msg = "H: no steady edge found (%d readings). Laptop edge 15 cm (the ruler) in front of the camera - try again." % len(rows_)
                    print("[camera H]", self.test_msg)
            pts = self._nopts
            if self.state not in ("AUTO", "RECOVER") and n != self._eyes_n:
                self._eyes_n = n                         # not racing: still SHOW what the pilot's eyes see
                try:
                    self.pilot.map = self.pilot.eyes.look(small)
                    chain = list(getattr(self.pilot.eyes, "chain", None) or [])
                    v_now = PILOT.dash_speed(self._sp_prev, chain, t_arr)
                    self._sp_prev = (t_arr, chain)
                    if v_now is not None:
                        self._sp_v += (max(v_now, 0.0) - self._sp_v) * 0.4
                        self._sp_ok = now
                except Exception:
                    pass
            target = None
            if self.race_t0 is not None and now - self.race_t0 >= 60.0 and self.state in ("AUTO", "RECOVER"):
                self.state = "STOP"; self.car.stop()
                self.test_msg = f"RACE OVER: {self.laps} laps, {self.putbacks} put-backs"
                print(f"[race] over: laps {self.laps}, put-backs {self.putbacks}, lap times {[round(t, 1) for t in self.lap_times]}")
                self.race_t0 = None
                self.end_race_files()
            if self.auto is not None:
                w, s = self.auto_step(now)
            elif self.test:
                w, s = self.test_command(now)
            elif self.state == "MANUAL":
                hand = self.hand_bytes(now)              # by hand: exact bytes, only while a key is held down
                w, s = self.manual[0], max(0.0, self.manual[1])
            elif self.state in ("AUTO", "RECOVER"):
                w, s = self.pilot_command(small, n, t_arr)
            else:
                w, s = 50.0, 0.0
            if self.auto is None and self.state not in ("AUTO", "RECOVER"):
                self.car.raw = hand if (self.state == "MANUAL" and not self.test) else None   # exact bytes: pilot, tests, by hand
            self.car.set(w, s)
            self.measure_response(small, now, t_arr, n)
            rl_ = self.resp["last"]                         # measured during this race: the driver uses it at once
            if rl_ is not None and 0.15 < rl_ < 1.5 and self.state in ("AUTO", "RECOVER"):
                d_ = float(np.clip(rl_ - 0.05, 0.15, 1.0))
                if abs(d_ - self.pilot.cfg["delay_s"]) > 0.02:
                    self.pilot.cfg["delay_s"] = d_
                    print("[race] measured: the car answers %.2f s late - the driver now counts on %.2f s" % (rl_, d_))
            self.maybe_other_reader()
            w_out, s_out = self.car.out
            self.speed.update(s_out)
            if self.state in ("AUTO", "RECOVER"):
                self.speed.v = float(self.pinfo.get("v", 0.0) or 0.0)   # the dial shows the speed measured from the dashes
            else:                                        # by hand too: measured from the dashes, never guessed from the throttle
                self.speed.v = self._sp_v if (now - self._sp_ok) < 0.6 else 0.0
            self.feed_old_drawing()
            loop_ms = (time.perf_counter() - t_loop) * 1000
            if not self.old_view:
                view = self.draw_game(frame, target, w_out, s_out, age * 1000)
            else:
                view = self.draw_pilot(self.draw(frame, pts, target, w_out, s_out, age * 1000, loop_ms))
            if self.rec is not None and n != getattr(self, "_rec_n", -1):
                self._rec_n = n
                self.rec[1].write(cv2.resize(view, (1280, 720)))
            self.csv.writerow([f"{now - self.t0:.3f}", n, f"{w_out:.1f}", f"{s_out:.1f}", f"{wheel_to_deg(w_out):.1f}",
                               f"{s_out:.0f}", f"{self.speed.v:.1f}", "TEST" if self.test else self.state,
                               f"{age*1000:.0f}", f"{loop_ms:.1f}", int(self.pinfo.get("state") == "GO"), self.laps, self.putbacks,
                               self.pinfo.get("state", "") if self.state in ("AUTO", "RECOVER") else "", f"{self.pinfo.get('u', 0):.2f}",
                               int(self._auto_cmd[1]) if self.state in ("AUTO", "RECOVER") else "", f"{self.pinfo.get('v', 0):.1f}", f"{self.pinfo.get('yaw', 0):.2f}",
                               f"{self.pinfo.get('free', 0):.0f}", self.pinfo.get("n_solid", ""), self.pinfo.get("n_dash", ""), self.pinfo.get("n_row", ""),
                               self.pinfo.get("specks", ""), f"{self.pinfo.get('r_left', 0):.1f}", f"{self.pinfo.get('r_right', 0):.1f}",
                               f"{self.pilot.cfg['cruise_byte']}", f"{self.pilot_ms:.1f}", int(bool(self.pinfo.get("no_power"))),
                               "" if self.resp["last"] is None else f"{self.resp['last']:.2f}",
                               "" if self.video.dec_threads is None else f"{self.video.dec_threads:.0f}", f"{self.pilot.cfg.get('delay_s', 0):.2f}",
                               "" if getattr(self.pilot, "hz_read", None) is None else f"{self.pilot.hz_read:.0f}",
                               f"{getattr(self.pilot.eyes, 'out_horizon', 195.0):.0f}", int(self.left_extra),
                               "" if self.car.raw is None else int(self.car.raw[0]), self.video.backend])
            if now - self._flush_t > 1.0:
                self.log.flush(); self._flush_t = now
            if menu:
                cv2.rectangle(view, (40, 60), (640, 420), (40, 0, 40), -1)
                for i, t in enumerate(["TEST MODE - press a number:", "1 video   2 steering (lift the car!)",
                                       "3 throttle (1 m floor)   4 watchdog", "5 line (car still)  6 streams",
                                       "7 command rate 20/50 Hz", "8 car test (1 m floor)  9 turning circles", "Esc back"]):
                    cv2.putText(view, t, (60, 110 + 40 * i), 0, 0.75, (255, 255, 255), 2)
                cv2.putText(view, "3, 8, 9: THE CAR DRIVES BY ITSELF, 8 at FULL power.", (60, 110 + 40 * 7), 0, 0.6, (0, 0, 255), 2)
                cv2.putText(view, "Floor, 1 m free in front. It starts 3 s after you press.", (60, 110 + 40 * 7 + 26), 0, 0.6, (0, 0, 255), 2)
            if self._h_row is not None and now < self._h_show:
                y_ = int(round(self._h_row * view.shape[0] / 360.0))
                cv2.line(view, (0, y_), (view.shape[1] - 1, y_), (0, 255, 0), 2)
            if not headless:
                cv2.imshow("Race", view)
            if getattr(self, "_pending_key", None) is not None:
                key = self._pending_key
            elif headless:
                self.last_view = view
                key = 255
                if script and time.perf_counter() - t_start >= script[0][0]:
                    key = norm_key(ord(script.pop(0)[1]))
                    cv2.imwrite(str(self.out_dir / f"shot_{int((time.perf_counter()-t_start)*10):04d}.jpg"), view)
            else:
                key = self.read_key(1)
            if key == 255:
                if (self.state in ("IDLE", "STOP") and not menu and self.auto is None and not self.test
                        and not self._hand_block and self.keys.api_ok and self.keys.any(now)):
                    self.enter_hand(now)
                continue
            ch = chr(key).lower() if key < 128 else ""
            self.keys.event(ch, now)
            if menu:
                tests = {"1": "video", "2": "steering", "3": "throttle", "4": "watchdog", "5": "line", "6": "streams", "7": "cmdrate"}
                if ch in tests:
                    self.state = "IDLE"; self.test = (tests[ch], now); self.gaps.clear()
                elif ch in ("8", "9") and self.auto is None and self.race_t0 is None:
                    self.start_auto(now, None if ch == "8" else CIRCLE_STEPS)
                menu = False
                continue
            if ch == "q" or key == 27:
                break
            if ch == " ":
                ch = "x"                                     # SPACE always stops the car, like X
            if ch in ("w", "a", "s", "d"):                  # W A S D always drive by hand - except while the car drives itself
                if self.state in ("AUTO", "RECOVER") or self.auto is not None:
                    self.test_msg = "the car is driving by itself - SPACE or X stops it"
                    continue
                if (self.state != "MANUAL" or self.test) and not self._hand_block:
                    self.enter_hand(now)
                continue                                     # the car moves only while the key is held (see hand_bytes)
            if ch == "c" and self.race_t0 is not None:
                self.test_msg = "the circle test is off during a race - press X first"
                continue
            if ch == "c" and self.auto is None and self.state != "MANUAL":
                self.start_auto(now, CIRCLE_STEPS)
                print("[circle test] four circles by itself: left 0x40, left 0x00, right 0xC0, right 0xFF. Best ON the board: its lines let the video measure each circle")
                continue
            if ch in ("+", "=", "-", "_"):
                d = 1 if ch in ("+", "=") else -1
                self.pilot.cfg["cruise_byte"] = int(np.clip(self.pilot.cfg["cruise_byte"] + d, 0x8C, 0xA8))
                cb = self.pilot.cfg["cruise_byte"]
                self.test_msg = f"Throttle (race and by hand): {round((cb - 0x80) / 0x7F * 100)} % (byte 0x{cb:02X})   + more   - less"
                print("[speed]", self.test_msg)
                continue
            if ch == "v":
                self.old_view = not self.old_view
                continue
            if ch == "e":
                self.left_extra = not self.left_extra
                self.test_msg = ("EXTRA LEFT is ON: full left now sends byte 0x00   (E = off)" if self.left_extra
                                 else "Extra left is off: full left sends byte 0x40, as before   (E = on)")
                print("[steer]", self.test_msg)
                continue
            if ch == "t":
                menu = True; self.test = None; self.test_msg = ""
                if self.state == "MANUAL":
                    self.car.raw = None; self.state = "IDLE"; self._hand_block = True
                    self.end_hand()
            elif ch == "m":
                self.enter_hand(now)
            elif ch == "g":
                self._hand_rec = False                   # a recording that is running simply goes on as the race film
                self.test = None; self.state = "AUTO"; self.lost_since = None; self.test_msg = "RACE: it follows the dashed line   (SPACE = stop,  + / - = throttle)   - REC on"
                self.race_t0 = now; self.laps, self.putbacks, self.lap_times, self._lap_t = 0, 0, [], now
                self.pilot.reset(); self.pinfo = {}; self._pilot_n = -1; self._auto_cmd = (50.0, 0x80)
                if not self.video.is_file:                   # how late the car answers depends on the video reader in use
                    self.pilot.cfg["delay_s"] = 0.17 if (self.video.one_thread and (self.video.dec_threads or 1) <= 1) else 0.80
                if self.resp["last"] is not None and 0.15 < self.resp["last"] < 1.5:
                    self.pilot.cfg["delay_s"] = float(np.clip(self.resp["last"] - 0.05, 0.2, 1.0))   # ... or better: what was just measured
                print("[race] the driver counts on the car answering %.2f s late" % self.pilot.cfg["delay_s"])
                if self.rec is None:
                    self.toggle_rec()          # every race is filmed: car camera + dashboard
                print("[race] start")
            elif ch == "l" and self.state != "MANUAL":
                self.laps += 1
                if self._lap_t is not None:
                    self.lap_times.append(now - self._lap_t)
                self._lap_t = now
                print(f"[race] lap {self.laps}  {self.lap_times[-1] if self.lap_times else 0:.1f} s")
            elif ch == "p" and self.state != "MANUAL":
                self.putbacks += 1
                self.pilot.reset()                       # the car was moved by hand: forget what was remembered
                print(f"[race] put-back {self.putbacks}")
            elif ch == "i":
                self.car.raw = None
                self.test = None; self.state = "IDLE"; self.test_msg = ""; self._hand_block = True
                self.end_hand()
            elif ch == "x":
                self.car.raw = None
                if self.auto is not None:
                    self.auto = None
                self.test = None; self.state = "STOP"; self.car.stop(); self.test_msg = "STOPPED   (G = race,  hold W A S D = drive by hand)"
                self._hand_block = True
                self.end_hand()
                if self.race_t0 is not None:
                    print(f"[race] stopped by hand at {now - self.race_t0:.1f} s: laps {self.laps}, put-backs {self.putbacks}")
                    self.race_t0 = None
                    self.end_race_files()
            elif ch == "r":
                self.toggle_rec()
            elif ch == "h":                                  # camera height test: edge at 15 cm
                if self.state in ("AUTO", "RECOVER"):
                    self.test_msg = "H works only while the car stands - press X first"
                else:
                    self._h_meas = {"t0": now, "rows": [], "n": -1}
                    self.test_msg = "H: measuring 2 s - car still, laptop front edge 15 cm (the ruler) in front of the camera..."
            elif ch == "b":                                  # "I just charged the car": the battery clock starts now
                self.charged_at = time.time()
                self.on_s, self._on_saved = 0.0, 0.0
                try:
                    (HERE / "charged_at.txt").write_text(str(self.charged_at))
                    (HERE / "car_on_time.txt").write_text("%.1f %.1f" % (self.charged_at, 0.0))
                except Exception:
                    pass
                self.test_msg = "Battery clock: charged NOW. It counts the time the car is switched ON (about 15 minutes per charge)."
                print("[battery] charged now")
        self.close()

    def hud_state(self, now, w_out, s_out, age, menu=False):
        """What the dashboard shows (see hud.py): the state in one word, the next step, speed, steering, clock, health."""
        racing = self.state in ("AUTO", "RECOVER")
        ps = self.pinfo.get("state") if racing else None
        live = not self.video.is_file
        if live and (age > 1.5 or not self.car.allow and age > 0.6):
            mode = "NO_VIDEO"
        elif self.auto is not None or self.test:
            mode = "DRIVING" if self.auto is not None else "STOPPED"
        elif self.state == "MANUAL":
            mode = "BY_HAND"
        elif racing:
            mode = {"GO": "DRIVING", "HOLD": "KEEPS_TURNING"}.get(ps, "NO_LINE")
        elif self.state == "STOP":
            mode = "STOPPED"
        else:
            mode = "READY"
        chain = list(getattr(self.pilot.eyes, "chain", None) or [])
        sp_known = racing or (now - self._sp_ok) < 0.6
        st = dict(mode=mode, line_seen=len(chain) >= 2,
                  clock_s=(max(0.0, 60.0 - (now - self.race_t0)) if self.race_t0 is not None else None),
                  laps=self.laps, best_lap_s=(min(self.lap_times) if self.lap_times else None), putbacks=self.putbacks,
                  speed_cm_s=(float(self.speed.v) if sp_known else None), throttle_pct=float(s_out),
                  steer_deg=float(wheel_to_deg(w_out)), max_steer_deg=float(CFG["max_steer_deg"]),
                  fps=(1.0 / np.mean(self.gaps[-30:]) if len(self.gaps) >= 5 else None),
                  age_ms=(age * 1000.0 if age > 0.3 else None),       # only shown when the picture is stale: the true delay is "response_s"
                  response_s=self.resp["last"], rec=self.rec is not None,
                  on_s=(float(self.on_s) if (self.charged_at is not None and 0 <= time.time() - self.charged_at < 4 * 3600) else None),
                  chain_cm=chain if (racing or mode in ("READY", "BY_HAND", "STOPPED")) else [],
                  target_cm=(self.pinfo.get("target") if racing else None),
                  cam=dict(f=self.pilot.cam.f, cx=self.pilot.cam.cx, horizon=float(getattr(self.pilot.eyes, "out_horizon", self.pilot.cam.horizon)),
                           height_cm=self.pilot.cam.height_cm, w=640))
        if st["target_cm"] is not None:
            st["target_cm"] = (float(st["target_cm"][0]), float(st["target_cm"][1]))
        msg = self.test_msg or ""
        if self.auto is not None or self.test:
            st["message"] = msg[:90] or "Test running - hands off the car"
            st["pill_override"] = ("TEST RUNNING", "SPACE stops it")
        elif mode in ("STOPPED",) and msg:
            st["message"] = msg[:90]
        elif mode == "READY" and msg:
            st["message"] = msg[:90]
        elif racing and ps == "GO" and not self.pinfo.get("rolling") and self.pinfo.get("pushes", 0) >= 3:
            st["pill_override"] = ("IT DOES NOT ROLL", "charge the car, or press + a few times")
        elif mode in ("READY", "STOPPED") and self.resp["last"] is not None and self.resp["last"] >= 0.6:
            st["message"] = "The car answers %.1f s late - it will miss bends. Send Claude the zip." % self.resp["last"]
        elif live and self.video.dec_threads and not self.video.one_thread and mode == "READY":
            st["message"] = "Old OpenCV: the picture arrives late"
        return st

    def measure_response(self, small, now, t_arr, n):
        """How late does the car answer? From the moment the throttle goes on (car standing, picture still) to the first
        picture that moves. Measured at every start, by itself; the result is shown and written to the log."""
        R = self.resp
        try:
            tb = int(self.car.raw[1]) if self.car.raw is not None else int(speed_to_byte(self.car.want[1]))
            on = tb > 0x82 and self.car.allow
            if n == R.get("n"):
                if not on:
                    R["armed"] = False
                elif not R["armed"] and not R.get("was_on", False) and now - R["still_since"] > 0.8:
                    R["armed"], R["t_cmd"] = True, now
                R["was_on"] = on
                return
            R["n"] = n
            g = cv2.resize(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32)
            g = g[100:180]                                           # only the floor: people walking in the room are not the car moving
            moved = False
            if R["prev"] is not None and R["prev"].shape == g.shape:
                if "win" not in R:
                    R["win"] = cv2.createHanningWindow((320, 80), cv2.CV_32F)
                (dx, dy), _ = cv2.phaseCorrelate(R["prev"], g, R["win"])
                moved = abs(dx) + abs(dy) > 0.20                     # at 320 px wide: clearly more than camera noise
            R["prev"] = g
            if moved and not R["armed"]:
                R["still_since"] = now
            if not on:
                R["armed"] = False
            elif not R["armed"] and not R.get("was_on", False) and now - R["still_since"] > 0.8:
                R["armed"], R["t_cmd"] = True, now                   # throttle just went on, the picture was still
            elif R["armed"]:
                if moved:
                    one = t_arr - R["t_cmd"]
                    R["armed"] = False
                    R["still_since"] = now
                    if 0.15 <= one <= 1.5:                           # under 0.15 s no command can have reached the car: something else moved
                        R["all"].append(one)
                        R["last"] = float(np.median(R["all"][-3:]))  # the middle of the last three starts
                        print("[delay] the car answered %.2f s after the throttle went on; middle of the last three: %.2f s (decoder threads: %s)"
                              % (one, R["last"], self.video.dec_threads))
                    else:
                        print("[delay] a reading of %.2f s was thrown away (not possible for the car)" % one)
                elif now - R["t_cmd"] > 3.0:
                    R["armed"] = False
            R["was_on"] = on
        except Exception:
            R["armed"] = False

    def maybe_other_reader(self):
        """The car answered 0.6 s late or more with the OpenCV reader, twice the time the driver can live with: try the
        other video reader, once, by itself. Only while the car is not racing (the video drops for a second or two)."""
        R = self.resp
        if (R["last"] is None or R["last"] < 0.6 or self.video.backend != "opencv" or not self.video.av_ok
                or self.state in ("AUTO", "RECOVER") or self.auto is not None or getattr(self, "_reader_tried", False)):
            return
        self._reader_tried = True
        if self.video.use_pyav():
            self.test_msg = "The car answered %.1f s late. Switched to the other video reader - press G again." % R["last"]
            print("[video]", self.test_msg)
            R["all"].clear(); R["last"] = None; R["armed"] = False

    HAND_MSG = "BY HAND: hold W = forward, S = back, A / D = steer. Let go = it stops.   + / - = throttle   SPACE = stop"

    def hand_bytes(self, now):
        """By hand, like a game: the car moves only while a key is held down. Returns (steering byte, throttle byte)."""
        k = self.keys
        fwd, back, left, right = k.held("w", now), k.held("s", now), k.held("a", now), k.held("d", now)
        if self._hand_block:
            if fwd or back or left or right:
                fwd = back = left = right = False            # still the old key press from before the stop
            else:
                self._hand_block = False
        dt_ = min(max(now - self._hand_t, 0.0), 0.1)
        self._hand_t = now
        aim = 50.0 + (50.0 if (right and not left) else 0.0) - (50.0 if (left and not right) else 0.0)
        step = 300.0 * dt_                                   # full lock in about 0.17 s, and the same back to straight
        self.manual[0] = float(np.clip(self.manual[0] + np.clip(aim - self.manual[0], -step, step), 0.0, 100.0))
        cb = int(np.clip(self.pilot.cfg["cruise_byte"], 0x8C, 0xA8))
        go = (fwd and not back) or (back and not fwd)
        if not go:
            self._hand_fwd_t = None
        elif self._hand_fwd_t is None:
            self._hand_fwd_t = now
        if go and now - self._hand_fwd_t < float(self.pilot.cfg.get("push_s", 0.5)):
            cb = max(cb, int(self.pilot.cfg.get("push_byte", cb)))   # from rest this car needs a short push (measured 20 Dec)
        tb = cb if (fwd and not back) else ((0x100 - cb) if (back and not fwd) else 0x80)
        self.manual[1] = round((tb - 0x80) / 0x7F * 100.0, 1)
        if tb != 0x80:
            self._hand_drove += dt_
            if self.rec is None:                             # driving by hand is filmed by itself, like a race
                self.toggle_rec()
                self._hand_rec = True
        return wheel_to_byte(self.manual[0]), tb

    def hand_tick(self, now):
        """Between two video pictures: keep the by-hand command fresh, so letting go stops the car at once."""
        if self.state == "MANUAL" and self.auto is None and not self.test:
            self.car.raw = self.hand_bytes(now)
            self.car.set(self.manual[0], max(0.0, self.manual[1]))
        else:
            if self._hand_block and not self.keys.any(now):
                self._hand_block = False
            self.car.set(*self.car.want)

    def enter_hand(self, now):
        self.test = None
        self.state = "MANUAL"
        self.manual = [50.0, 0.0]
        self._hand_t = now
        self._hand_fwd_t = None
        self._hand_drove = 0.0
        self.test_msg = self.HAND_MSG

    def end_hand(self):
        """Leaving by-hand driving: close its recording and zip the folder (quietly, no folder window)."""
        if not self._hand_rec:
            return
        self._hand_rec = False
        if self.rec is not None and self.auto is None and self.race_t0 is None:
            self.toggle_rec()
            if self._hand_drove > 2.0:
                def work():
                    import shutil
                    try:
                        self.log.flush()
                        z = shutil.make_archive(str(self.out_dir), "zip", str(self.out_dir))
                        self.test_msg = f"STOPPED.  Your drive by hand is saved: Races\\{Path(z).name}"
                        print("[hand] saved", z)
                    except Exception as e:
                        print("[hand] zip failed:", e)
                self.zip_thread = threading.Thread(target=work, daemon=True)
                self.zip_thread.start()

    def read_key(self, ms):
        try:
            code = cv2.waitKeyEx(ms)
        except Exception:
            code = cv2.waitKey(ms)
        return norm_key(code)

    def start_auto(self, now, steps=None):
        """A = AUTOMATIC CAR TEST: every move runs by itself, everything is recorded and measured.
        C = TURNING-CIRCLE TEST: full lock one way, then the other, slowly, so you can measure both circles."""
        self.test = None; self.state = "IDLE"
        own = self.rec is None
        if own:
            self.toggle_rec()
        steps = [("GET READY - the car will drive BY ITSELF in 3 seconds (SPACE cancels)", 0x80, 0x80, 3.0)] + list(steps or AUTO_STEPS)
        self.auto = {"own_rec": own, "t0": now, "k": -1, "cmds": [], "stamp": self.rec_stamp, "steps": steps}
        self.test_msg = "GET READY - the car will drive BY ITSELF in 3 seconds (SPACE cancels)"

    def auto_step(self, now):
        a = self.auto
        el, acc = now - a["t0"], 0.0
        steps = a.get("steps", AUTO_STEPS)
        for k, (what, sb, tb, secs) in enumerate(steps):
            acc += secs
            if el < acc:
                if k != a["k"]:
                    a["k"] = k
                    a["cmds"].append((now, what, sb, tb))
                    print(f"[test] {what}")
                self.car.raw = (sb, tb)
                self.test_msg = f"TEST {k+1}/{len(steps)}: {what}  (hands off)"
                return 50.0, 0.0
        # finished: stop, stop recording, analyse in the background
        self.car.raw = None
        self.car.stop()
        cmds, stamp = a["cmds"], a["stamp"]
        self.auto = None
        with open(self.out_dir / "auto_commands.csv", "w") as fh:
            fh.write("time,step,steering_byte,throttle_byte\n")
            for t, what, sb, tb in cmds:
                fh.write(f"{t:.4f},{what},{sb},{tb}\n")
        if self.rec is not None and a.get("own_rec", True):
            self.toggle_rec()
        self.test_msg = "AUTO TEST done - measuring the video..."
        def work():
            try:
                rep = analyse_auto(self.out_dir, self.out_dir / f"original_{stamp}.mp4",
                                   self.out_dir / f"original_{stamp}_frames.csv", cmds)
            except Exception as e:
                rep = f"analysis failed: {e!r}"
            (self.out_dir / "AUTO_TEST_RESULT.txt").write_text(rep)
            print(rep)
            try:
                import shutil
                z = shutil.make_archive(str(self.out_dir), "zip", str(self.out_dir))
                self.test_msg = f"AUTO TEST saved: send {Path(z).name} (on the Desktop) to Claude"
            except Exception as e:
                self.test_msg = f"AUTO TEST saved in {self.out_dir.name} (zip failed: {e})"
        threading.Thread(target=work, daemon=True).start()
        return 50.0, 0.0

    def end_race_files(self):
        """Race over: stop the recording and zip the whole folder (videos + telemetry) for Claude."""
        if self.rec is not None:
            self.toggle_rec()
        msg = self.test_msg
        def work():
            import shutil
            try:
                self.log.flush()
                z = shutil.make_archive(str(self.out_dir), "zip", str(self.out_dir))
                self.test_msg = f"{msg}  |  SAVED: Races\\{Path(z).name} (next to the app) - send it to Claude"
                print("[race] saved", z)
                show_in_explorer(z)
            except Exception as e:
                self.test_msg = f"{msg}  |  saved in {self.out_dir} (zip failed: {e})"
                print("[race] zip failed:", e)
        self.zip_thread = threading.Thread(target=work, daemon=True)
        self.zip_thread.start()

    def toggle_rec(self):
        if self.rec is None:
            stamp = dt.datetime.now().strftime("%H%M%S")
            self.rec_stamp = stamp
            four = cv2.VideoWriter_fourcc(*"mp4v")
            self.rec = (cv2.VideoWriter(str(self.out_dir / f"original_{stamp}.mp4"), four, 20, (1280, 720)),
                        cv2.VideoWriter(str(self.out_dir / f"overlay_{stamp}.mp4"), four, 20, (1280, 720)),
                        open(self.out_dir / f"original_{stamp}_frames.csv", "w"))
            self.rec[2].write("frame,arrival_time\n")
            jd = self.out_dir / f"frames_{stamp}"
            jd.mkdir(parents=True, exist_ok=True)
            self.video.jpg_dir = jd
            if not (self.rec[0].isOpened() and self.rec[1].isOpened()):
                print("[rec] WARNING: the video writer did not open - only the JPEG frames are saved")
            print(f"[rec] recording -> {self.out_dir}")
            self.video.frame_log, self.video.writer = self.rec[2], self.rec[0]
        else:
            self.video.writer = None; self.video.frame_log = None; self.video.jpg_dir = None
            time.sleep(0.05)
            self.rec[0].release(); self.rec[1].release(); self.rec[2].close(); self.rec = None

    def close(self):
        self.car.close()
        try:
            (HERE / "car_on_time.txt").write_text("%.1f %.1f" % (self.charged_at or 0.0, self.on_s))
        except Exception:
            pass
        if self.rec is not None:
            self.toggle_rec()
        if self.zip_thread is not None:
            self.zip_thread.join(timeout=120)
        self.log.close()
        try:                                     # whatever the car sent back (battery? status?) goes into the zip too
            with open(self.out_dir / "car_replies.csv", "w") as fh:
                fh.write("time,from,hex\n")
                for t_, a_, h_ in self.car.replies:
                    fh.write(f"{t_ - self.t0:.3f},{a_},{h_}\n")
            print(f"[car] packets received from the car: {self.car.n_replies}")
        except Exception as e:
            print("[car] could not save car_replies.csv:", e)
        try:                                     # always leave ONE zip with everything (videos, frames, telemetry)
            import shutil
            z = shutil.make_archive(str(self.out_dir), "zip", str(self.out_dir))
            print("Saved:", z)
            show_in_explorer(z)
        except Exception as e:
            print("Saved to", self.out_dir, "(zip failed:", e, ")")
        try:                                     # the video is closed LAST: everything is already saved by now
            self.video.close()
        except Exception as e:
            print("[video] closing:", e)
        cv2.destroyAllWindows()


class _Tee:
    """Everything printed also goes to race_app_log.txt (for sending back after switching WiFi)."""
    def __init__(self, stream, fh):
        self.s, self.f = stream, fh
    def write(self, x):
        try:
            self.s.write(x)
        except Exception:
            pass
        self.f.write(x); self.f.flush()
    def flush(self):
        try:
            self.s.flush()
        except Exception:
            pass


if __name__ == "__main__":
    _log = open(HERE / "race_app_log.txt", "a", encoding="utf-8")
    _log.write(f"\n===== {dt.datetime.now():%Y-%m-%d %H:%M:%S} =====\n")
    sys.stdout, sys.stderr = _Tee(sys.stdout, _log), _Tee(sys.stderr, _log)
    print("Race App v17 starting... (a window called 'Race' opens; it says 'waiting for video' until the car's video arrives)")
    try:
        import platform
        print("[versions] python %s, opencv %s, numpy %s, cpu cores %s, %s" % (platform.python_version(), cv2.__version__, np.__version__, os.cpu_count(), platform.platform()))
        try:
            import av
            print("[versions] the other video reader (PyAV %s) is installed: used only if the car answers late" % av.__version__)
        except Exception:
            print("[versions] the other video reader (PyAV) is not installed")
    except Exception as e:
        print("[versions] could not read them:", e)
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="play an FPV video file instead of the car (nothing is sent)")
    ap.add_argument("--selftest", action="store_true", help="no window: press keys by script and save screenshots")
    ap.add_argument("--autotest", action="store_true", help="no window: run the automatic car test once and quit")
    a = ap.parse_args()
    try:
        app = App(a)
    except Exception:
        import traceback
        tb = traceback.format_exc()
        print("ERROR while starting:", tb)
        Path("race_app_error.txt").write_text(tb)
        print("Saved race_app_error.txt next to the app - send it to Claude.")
        input("Enter to close")
        raise SystemExit(1)
    try:
        app.run([(2, "a"), (31, "q")] if a.autotest else [(2, "g"), (6, "m"), (6.5, "w"), (7, "w"), (7.5, "d"), (9, "t"), (9.5, "1"), (16, "t"), (16.5, "4"), (19.5, "i"), (20, "q")]
                if (a.selftest or a.autotest) else None)
    except Exception as e:
        import traceback
        app.car.close()
        tb = traceback.format_exc()
        print("ERROR:", tb)
        Path("race_app_error.txt").write_text(tb)
        print("Saved race_app_error.txt next to the app - send it to Claude.")
        input("Enter to close")
