"""The racing-game instruments over a picture: laps and time, what the car does, round map, speedometer, steering wheel, finish flag, the big red warning. How they look is in hud_art.py.

Hud().draw(picture, i) -> 1280 x 720 picture. picture = BGR of any size, it fills the window (it is not changed itself). i = dict, every key may be missing (then that instrument is not drawn):
  word      what the car does now ("WARM-UP", "RACE", "BACK", "READY", "YOU DRIVE", ...)      note     one short line (which keys work)
  v         speed now, cm/s                                    v_max    end of the gauge, cm/s (default 95 = 3.4 km/h)
  throttle  -1 (backwards) to 1                                steer    -1 (full left) to +1 (full right)              gear    "4 of 6", "auto", ...
  laps      laps so far (float)      last, best   lap times in s       time    seconds since the start       left    seconds left (None = no limit)
  car       (x, y, heading)  cm, rad                           mid, edges, plan, trail    the road for the round map: arrays (n, 2) in cm; edges = list of arrays: left and right, or more pieces
  closed    True when mid/edges are a whole loop               start    (x, y, heading) of the start and finish line
  warning   text of the big red warning in the middle, or None
  flag      False = no big finish flag in the picture (for a view from above)      lift    so many pixels higher are the two lower instruments (default 0)
  source    "REAL CAR" or "SIMULATION": stands beside the round map all the time
A value that is not a number (NaN) means "not measured just now": the instrument stays where it was."""
import math
import time

import cv2
import numpy as np

import hud_art as art
import ui
from hud_art import ICE, NEON, Layer, letters, loop, put, write

W, H, ROAD = 1280, 720, (64, 41, 28)                       # the window; the ground of the road in the round map
WORDS = {"RACE": ui.GREEN, "READY": ui.GREEN, "MAP READY": ui.GREEN, "WARM-UP": ui.CYAN, "LEARN": ui.CYAN, "FIND": ui.CYAN, "YOU DRIVE": ui.YELLOW}
TROUBLE = {"LOST", "PULLS BACK", "NO PICTURE", "WRONG WAY", "OFF THE ROAD", "PUT BACK", "PLACE JUMPS"}      # these words stand on a red strip with a sign


# ---------------------------------------------------------------- values that can be trusted
def number(i, key):
    """A usable number or None"""
    try:
        x = float(i.get(key))
        return x if math.isfinite(x) else None
    except (TypeError, ValueError, OverflowError):
        return None


def points(P, last=0):
    """A line as (n, 2) numbers without holes, or None; last = only so many points from its end"""
    try:
        P = np.asarray(P[-last:], float)[:, :2]
        good = np.isfinite(P)
        P = P if good.all() else P[good.all(1)]
        return np.clip(P, -1e5, 1e5) if len(P) >= 2 and P.shape == (len(P), 2) else None
    except (TypeError, ValueError, IndexError, KeyError, OverflowError):
        return None


def pose(P):
    """(x, y, heading) or None"""
    try:
        P = np.asarray(P, float).ravel()[:3]
        return P if len(P) == 3 and np.isfinite(P).all() and np.abs(P).max() < 1e5 else None
    except (TypeError, ValueError, OverflowError):
        return None


def words(i, key, most):
    """A text in one line, at most so many letters"""
    x = i.get(key)
    return x.replace("\n", " ").replace("\t", " ").strip()[:most] if isinstance(x, str) else ""


def yes(x):
    """True or not, also when it is something strange"""
    return isinstance(x, (bool, int, np.bool_)) and bool(x)


def clock(s):
    n = int(min(max(s, 0), 5999) * 10)
    return "%02d:%02d.%d" % (n // 600, n // 10 % 60, n % 10)


def figures(out, words, x, y, size, color):
    """A number whose digits all take the same room, so nothing jumps when it changes. Gives its width"""
    x0 = x
    for c in words:
        w = (0.76 if c.isdigit() else 0.38) * size
        put(out, letters(c, size, color, 0.0, True), x + w / 2, y)
        x += w
    return x - x0


# ---------------------------------------------------------------- lines on the board
def length(P):
    """How far it is along the line to each of its points"""
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])


def thin(P, cm):
    """Points that lie closer together than this are not needed"""
    keep = np.diff(np.floor(length(P) / cm)) > 0
    keep[-1] = True
    return P[np.concatenate([[True], keep])]


def pieces(P):
    """The line cut where it jumps (more than 12 cm and much more than usual): there the road was not seen"""
    d = np.hypot(*np.diff(P, axis=0).T)
    return [q for q in np.split(P, np.flatnonzero(d > max(12, 4 * np.median(d))) + 1) if len(q) > 1]


def fade(color, f):
    """1 = the colour, 0 = the ground of the road"""
    return tuple(r + (q - r) * f for q, r in zip(color, ROAD))


class RoundMap:
    """What is around the car, 45 cm in every direction; the car always looks up. The road is drawn once as one big picture (north up); every time it is only turned and the round piece cut out"""
    S, M, R, K, LOW = 264, 132, 112, 2.45, 28            # its size, its middle, radius, pixels per cm, so far the car stands under the middle

    def __init__(self):
        self.glass, self.rim, self.round = art.round_map(self.S, self.R, self.LOW)
        self.road, self.known, self.made, self.at = None, None, 0.0, np.zeros(2)

    def draw_road(self, mid, edges):
        """(picture of the whole road, its corner in cm, its pixels per cm): surface, dashes, edges, glow"""
        P = np.vstack([q for q in (mid, *edges) if q is not None])
        lo, wide = P.min(0), np.ptp(P, 0)
        k = min(self.K, 2400 / max(wide.max(), 1))
        w, h = (int(q * k) + 41 for q in wide)
        img, ground, dots = np.zeros((h, w, 3), np.uint8), np.zeros((h, w, 3), np.uint8), lambda q: np.round(((q - lo) * k + 20) * 16).astype(np.int32)
        for P in pieces(mid) if mid is not None else ():
            s = length(P)
            t = np.arange(0, min(s[-1], 20000), 2.0)
            Q = dots(np.stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], 1))
            cv2.polylines(ground, [Q], False, ROAD, max(round(9.5 * k), 1), cv2.LINE_AA, 4)
            cv2.polylines(img, [Q[j:j + 3] for j in range(0, len(Q), 4)], False, (225, 195, 125), 1, cv2.LINE_AA, 4)
        cv2.polylines(img, [dots(P) for q in edges for P in pieces(q)], False, ICE, 1, cv2.LINE_AA, 4)
        glow = cv2.GaussianBlur(cv2.resize(img, (w // 4 + 1, h // 4 + 1), interpolation=cv2.INTER_AREA), (0, 0), 1.5)
        return cv2.add(cv2.add(cv2.add(img, img), ground), cv2.resize(glow, (w, h))), lo, k      # the lines twice: turning makes thin lines a bit darker

    def around(self, car):
        """The piece of the road around the car, turned so that the car looks up"""
        if self.road is None:
            return np.zeros((self.S, self.S, 3), np.uint8)
        (img, lo, k), c, s, m, low = self.road, math.cos(car[2]), math.sin(car[2]), self.M, self.M + self.LOW
        f, (x, y) = k / self.K, (car[:2] - lo) * k + 20
        A = np.array([[f * s, -f * c, x + f * (low * c - m * s)], [-f * c, -f * s, y + f * (low * s + m * c)]])      # pixel of the map -> pixel of the big picture
        return cv2.warpAffine(img, A, (self.S, self.S), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    def see(self, P, car):
        """Points on the board (cm) -> pixels of the map"""
        d, c, s = P - car[:2], math.cos(car[2]), math.sin(car[2])
        Q = np.stack([self.M + self.K * (d[:, 0] * s - d[:, 1] * c), self.M + self.LOW - self.K * (d[:, 0] * c + d[:, 1] * s)], 1)
        return np.clip(Q, -9000, 9000)

    def way(self, img, Q, color, use=True):
        """A driven or planned way as a neon line, only the pieces that touch the map; use = which pieces at all"""
        S, x, y = self.S, Q[:, 0], Q[:, 1]
        k = np.flatnonzero((np.minimum(x[:-1], x[1:]) < S) & (np.maximum(x[:-1], x[1:]) > 0) & (np.minimum(y[:-1], y[1:]) < S) & (np.maximum(y[:-1], y[1:]) > 0) & use)
        if len(k):
            Z, cut = np.round(Q * 16).astype(np.int32), np.flatnonzero(np.diff(k) > 1)
            runs = [Z[a:b + 2] for a, b in zip([k[0], *k[cut + 1]], [*k[cut], k[-1]])]
            cv2.polylines(img, runs, False, fade(color, 0.35), 5, cv2.LINE_AA, 4)
            cv2.polylines(img, runs, False, color, 2, cv2.LINE_AA, 4)

    def draw(self, out, x, y, i, car, mid, t):
        """The road, the plan (orange dashes) and the driven way (a whole yellow line); mid = the middle of the road, t = the time now"""
        edges, plan, trail = i.get("edges"), points(i.get("plan")), points(i.get("trail"), 700)
        edges = [q for q in map(points, edges[-20:] if isinstance(edges, (list, tuple)) or np.ndim(edges) == 3 else ()) if q is not None]
        known = [(len(q), q.sum(), q[0, 0], q[-1, 1]) for q in (mid, *edges) if q is not None], yes(i.get("closed"))
        jump, self.at = math.hypot(*(car[:2] - self.at)) > 30, car[:2]                                      # another drive, or another time of it
        if known != self.known and (abs(t - self.made) > 0.25 or jump or self.road is None or not known[0]):      # when it learns the road, that grows with every picture: 4 times a second is enough
            self.road, self.known, self.made = self.draw_road(mid, [loop(q) for q in edges] if known[1] else edges) if known[0] else None, known, t
        img = self.around(car)
        if plan is not None:
            P = thin(plan, 4)
            self.way(img, self.see(P, car), ui.ORANGE, np.arange(len(P) - 1) % 2 == 0)
        if trail is not None:
            P = thin(trail, 5)
            s = length(P)
            back, Q = s[-1] - s[1:], self.see(P, car)                             # so many cm ago
            for a, b, f in ((170, 260, 0.35), (90, 170, 0.6), (-1, 90, 1.0)):
                self.way(img, Q, fade(ui.YELLOW, f), (back >= a) & (back < b) & (np.diff(s) < 12))      # a jump of more than 12 cm is not a way
        img = cv2.min(img, self.round)
        solid = cv2.max(cv2.max(cv2.extractChannel(img, 0), cv2.extractChannel(img, 1)), cv2.extractChannel(img, 2))      # the brighter a line, the less is seen through it
        put(out, Layer(cv2.add(img, self.glass.light), cv2.min(self.glass.hole, cv2.cvtColor(255 - solid, cv2.COLOR_GRAY2BGR))), x, y)

    def start_line(self, out, x, y, start, car):
        """The chequered line across the road. Gives the place for the small flag on the rim when the line is outside the map but near, else None"""
        dx, dy = self.see(start[None, :2], car)[0] - self.M
        far, left, top = math.hypot(dx, dy), x + self.M + dx - 23.5, y + self.M + dy - 23.5
        if far > self.R - 14:
            return (x + self.M + dx / far * self.R, y + self.M + dy / far * self.R) if far < 150 * self.K else None
        put(out, art.turned(art.strip(), math.degrees(car[2] - start[2]), left % 1, top % 1), left, top)


# ---------------------------------------------------------------- all instruments
class Hud:
    """It remembers only what makes the movement smooth.   now = the clock (another one only for testing)"""

    def __init__(self, now=time.perf_counter):
        self.now, self.t, self.dt, self.shown, self.mistake = now, None, 0.0, {}, None
        self.car, self.start, self.mid, self.lift = None, None, None, 0
        self.map, self.wheel, self.plate, (self.speed, self.figures), self.flags = RoundMap(), art.wheel(), art.plate(), art.gauge(), [art.flag(k) for k in range(12)]
        self.right, self.left, self.forward, self.backward = art.scales()

    def smooth(self, key, to, seconds):
        """Nothing jumps: every picture it goes a part of the way that is left"""
        self.shown[key] = to + (self.shown.get(key, to) - to) * math.exp(-self.dt / seconds)
        return self.shown[key]

    def value(self, i, key, most, seconds):
        """The number as the instrument shows it. None = there is no such instrument; not a number = the last one stays"""
        x = number(i, key)
        if x is None:
            return None if i.get(key) is None else self.shown.get(key)
        return self.smooth(key, min(max(x, -most), most), seconds)

    def look_around(self, out, i):
        """Where the car and the road are; the start line is put onto the road, square to it"""
        self.car, self.start, self.mid, self.lift = pose(i.get("car")), pose(i.get("start")), points(i.get("mid")), int(min(max(number(i, "lift") or 0, 0), H))
        if self.mid is not None and yes(i.get("closed")):
            self.mid = loop(self.mid)
        if self.mid is not None and self.start is not None:
            away = np.hypot(*(self.mid[:-1] - self.start[:2]).T)
            k = int(np.argmin(away))
            if away[k] < 12:
                d = self.mid[min(k + 2, len(self.mid) - 1)] - self.mid[max(k - 2, 0)]
                self.start = np.array([*self.mid[k], math.atan2(d[1], d[0])])

    def way_to_start(self):
        """So many cm the car still has to go to the start line: along the road when that is a loop, else straight on; and its direction in rad, plus = left"""
        to, P = self.start[:2] - self.car[:2], self.mid
        side = (math.atan2(to[1], to[0]) - self.car[2] + math.pi) % (2 * math.pi) - math.pi
        if P is None or len(P) < 10 or math.hypot(*(P[0] - P[-1])) > 1:
            return math.hypot(*to) if abs(side) < 1.0 else 1e9, side
        s, (a, b) = length(P), (int(np.argmin(np.hypot(*(P[:-1] - q[:2]).T))) for q in (self.car, self.start))
        d = P[a + 1] - P[a]
        return (s[b] - s[a]) * (1 if d[0] * math.cos(self.car[2]) + d[1] * math.sin(self.car[2]) > 0 else -1) % max(s[-1], 1.0), side

    def draw_flag(self, out, i):
        """The finish flag comes up when the start line is less than 75 cm away in driving direction, over the place where it is"""
        near = False
        if self.car is not None and self.start is not None and i.get("flag") is not False:
            way, side = self.way_to_start()
            near = 4 < way < 75
            if near:
                self.smooth("side", -520 * math.tan(min(max(side, -0.48), 0.48)), 0.15)
                self.smooth("way", way, 0.1)
        up = self.smooth("up", float(near), 0.12)
        if up > 0.03:
            put(out, self.flags[int(self.t * 12) % 12], 547 + self.shown.get("side", 0), 104 + 60 * (1 - self.shown.get("way", 0) / 75) - 16 * (1 - up), up)

    def draw_map(self, out, i):
        if self.car is not None:
            x, y = W - 270, 4
            self.map.draw(out, x, y, i, self.car, self.mid, self.t)
            place = None if self.start is None else self.map.start_line(out, x, y, self.start, self.car)
            put(out, self.map.rim, x, y)
            if place:
                put(out, art.small_flag(), place[0] - 20, place[1] - 20)

    def draw_wheel(self, out, i):
        steer, gas, x, y = self.value(i, "steer", 1, 0.06), self.value(i, "throttle", 1, 0.06), 14, H - 226 - self.lift
        if steer is not None:
            put(out, art.turned(self.wheel, 90 * steer), x, y)
            self.right.put(out, x, y, steer)
            self.left.put(out, x, y, -steer)
            if abs(steer) > 0.96:                                                 # as far as it goes
                put(out, art.chip(150, 30), x + 45, y - 30)
                write(out, "FULL LEFT" if steer < 0 else "FULL RIGHT", x + 124, y - 8, 19, ui.WHITE, "center")
        if gas is not None:
            self.forward.put(out, x + 226, y + 11, gas)
            self.backward.put(out, x + 226, y + 11, -gas)
            write(out, "THROTTLE", x + 264, y + 219, 15, ui.WHITE, "center")

    def draw_gauge(self, out, i):
        v, top, x, y = self.value(i, "v", 999, 0.12), max(number(i, "v_max") or 95.0, 5.0), W - 302, H - 274 - self.lift
        if v is None:
            return
        self.speed.put(out, x, y, abs(v) / top)
        for k in range(0, int(min(top * 0.036, 40)) + 1, max(int(top * 0.036 / 6), 1)):
            a = math.radians(135 + 270 * k / (top * 0.036))
            write(out, "%d" % k, x + 150 + 83 * math.cos(a), y + 156 + 83 * math.sin(a), 15, (235, 200, 150), "center")
        s = "%.1f" % (abs(v) * 0.036)
        px = x + 150 - (47 * (len(s) - 1) + 14) / 2 - 16
        for d in s:
            if d == ".":
                cv2.circle(out, (int(px + 18), y + 180), 4, ICE, -1, cv2.LINE_AA)
                px += 14
            else:
                put(out, self.figures[d], px, y + 105)
                px += 47
        write(out, "km/h", x + 150, y + 212, 20, ui.WHITE, "center")
        gear = words(i, "gear", 12)
        if v < -1.5:
            write(out, "REVERSE", x + 150, y + 99, 16, ui.WHITE, "center")
        elif gear:
            write(out, "GEAR " + gear, x + 150, y + 99, 15, ui.YELLOW, "center")

    def draw_laps(self, out, i):
        laps, left, sec, last, best = (number(i, k) for k in ("laps", "left", "time", "last", "best"))
        if laps is not None:
            put(out, art.chip(300, 48, True), 24, 20)
            w = figures(out, "%.1f" % laps, 52, 60, 36, ui.CYAN)
            write(out, "LAPS", 64 + w, 60, 19, ui.CYAN)
        if left is not None or sec is not None:
            put(out, art.chip(300, 48, True), 24, 74)
            w = figures(out, clock(sec if left is None else left), 52, 114, 36, ui.YELLOW if left is not None and left < 10 else ui.WHITE)
            write(out, "TIME" if left is None else "LEFT", 64 + w, 114, 19, ui.WHITE)
        if last is not None or best is not None:
            put(out, art.chip(300, 30, True), 24, 128)
        for name, s, x in (("LAST", last, 48), ("BEST", best, 164)):
            if s is not None:
                w = write(out, name, x, 150, 15, ui.WHITE)
                figures(out, "%.1f" % s, x + w + 7, 150, 20, ui.WHITE)

    def draw_distance(self, out, i):
        """The bar at the top: its whole length is all the road of the race (goal, in laps), a mark at every full lap, the yellow car where it is by now, the chequered end = the end of the race. White notch = where the time is"""
        laps, goal, share = (number(i, k) for k in ("laps", "goal", "share"))
        if laps is None or goal is None or goal < 0.2:
            self.shown.pop("goal", None)
            return
        x, y, w, goal = 24, 3, 1116, self.smooth("goal", goal, 0.4)
        empty, lit, end, notch = art.distance(w)
        at = lambda q: x + w * min(max(q / max(goal, laps, 0.2), 0.0), 1.0)
        put(out, empty, x, y)
        to = int(at(laps)) - x
        if to > 2:
            put(out, Layer(lit.light[:, :to + 4], lit.hole[:, :to + 4], lit.x, lit.y), x, y)
        every = 1 if goal < 24 else 5
        for k in range(every, int(goal - 0.02) + 1, every):
            p = at(k)
            cv2.line(out, (int(p + 4), y), (int(p), y + 13), ui.WHITE, 2, cv2.LINE_AA)
            if p < x + w - 26:
                write(out, "%d" % k, p + 6, y + 12, 13, ui.WHITE)
        put(out, end, x + w, y)
        write(out, "%.1f LAPS" % goal, x + w + 34, y + 13, 14, ui.WHITE)
        if share is not None:
            put(out, notch, at(share * goal) + 2, y)
        put(out, art.small_car(), at(laps) + 2, y + 7)
    def draw_word(self, out, i):
        word, note = words(i, "word", 24), words(i, "note", 110)
        if word:
            bad = word in TROUBLE
            w = art.wide(word, 34) // 20 * 20 + (160 if bad else 100)
            put(out, art.chip(w, 48, False, bad), 640 - w // 2, 20)
            write(out, word, 660 if bad else 640, 60, 34, ui.WHITE if bad else WORDS.get(word, ui.WHITE), "center")
            if bad:
                put(out, art.sign(), 640 - w // 2 + 22, 24)
        if note:
            w = min(int(art.wide(note, 17)), 620) // 20 * 20 + 60
            put(out, art.chip(w, 26), 640 - w // 2, 73 if word else 27)
            write(out, note, 640, 92 if word else 46, int(17 * min(620 / max(art.wide(note, 17), 1), 1)), (240, 230, 225), "center")      # never into the corners

    def draw_warning(self, out, i):
        text = words(i, "warning", 32)
        if text:
            (back, bands, stripes), x, y, p, k = self.plate, 260, 205, 0.86 + 0.14 * math.sin(self.t * 7), int(self.t * 40) % 52
            put(out, back, x, y, p)
            for band in bands:                                                    # the stripes move along inside their bands
                put(out, Layer(cv2.multiply(stripes[:, k:k + band.light.shape[1]], band.light, scale=1 / 255), band.hole, band.x, band.y), x, y, p)
            write(out, "WARNING", 640, y + (149 if text != "WARNING" else 164), 80, ui.WHITE, "center", 0.5)
            if text != "WARNING":
                write(out, text, 640, y + 188, 28, ui.WHITE, "center")

    def draw_source(self, out, i):
        source = words(i, "source", 12)
        if source:
            ui.tag(out, source)

    def draw(self, picture, i):
        now = self.now()
        self.dt, self.t = 0.0 if self.t is None else min(max(now - self.t, 0.0), 0.5), now
        try:
            out = cv2.resize(picture, (W, H), interpolation=cv2.INTER_LINEAR)
            out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR) if out.ndim == 2 else out
        except cv2.error:                                                         # no picture yet
            out = None
        if out is None or out.shape != (H, W, 3) or out.dtype != np.uint8:
            out = np.full((H, W, 3), ui.NIGHT, np.uint8)
        for part in (self.look_around, self.draw_distance, self.draw_flag, self.draw_map, self.draw_wheel, self.draw_gauge, self.draw_laps, self.draw_word, self.draw_source, self.draw_warning):
            try:
                part(out, i or {})
            except Exception as e:                                                # one instrument that fails must not take the picture away
                self.mistake = "%s: %s: %s" % (part.__name__, type(e).__name__, e)
        return out
