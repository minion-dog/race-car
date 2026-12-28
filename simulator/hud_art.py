"""How the instruments look: everything that does not move is drawn here, once, and kept (lru_cache). hud.py only lays it on the picture.
It is drawn four times as big and made small again: smooth edges. A finished part is a Layer: a small picture with transparent places and a quiet light round it."""
import math
import os
from functools import lru_cache

import cv2
import numpy as np

import ui

INK, ICE, NEON, DEEP = (40, 31, 27), (255, 246, 205), (255, 205, 40), (128, 58, 20)      # dark glass, nearly white blue, bright blue, dark blue
GLOW = 0.28                                                 # how strong lit parts shine on what is around them: a little, the room is light
SEVEN = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg"}      # which of the seven strokes a figure has


# ---------------------------------------------------------------- shapes
def arc(x, y, r, a=0.0, b=360.0):
    """Points on a circle; angles in degrees, clockwise, 0 = right, 270 = top"""
    t = np.radians(np.linspace(a, b, int(abs(b - a) / 3) + 3))
    return np.stack([x + r * np.cos(t), y + r * np.sin(t)], 1)


def loop(P):
    """A line that comes back to its first point"""
    return np.vstack([P, P[:1]])


def shape(w, h, *parts, thick=0):
    """Smooth mask 0 to 1 of filled shapes, or of lines when thick is given"""
    big = np.zeros((h * 4, w * 4), np.uint8)
    for p in parts:
        p = np.round(np.asarray(p, float) * 4).astype(np.int32)
        cv2.polylines(big, [p], False, 255, int(thick * 4)) if thick else cv2.fillPoly(big, [p], 255)
    return cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def tint(mask, color):
    """The mask in one colour, or in the colours of a picture"""
    return cv2.merge([mask * c for c in (cv2.split(color) if np.ndim(color) == 3 else map(float, color))])


def heat(f):
    """Green, yellow, red for 0 to 1"""
    a, b, f = ((90, 235, 60), (20, 225, 255), f / 0.5) if f < 0.5 else ((20, 225, 255), (45, 30, 255), f / 0.5 - 1)
    return tuple(p + (q - p) * min(f, 1.0) for p, q in zip(a, b))


# ---------------------------------------------------------------- layers
class Layer:
    """light = the colours it adds, hole = how much stays of what is behind it (255 = all). Light without a hole only shines: the neon glow"""

    def __init__(self, light, hole, x=0, y=0):
        self.light, self.hole, self.x, self.y = light, hole, x, y

    def fill(self, mask, color, alpha=1.0):
        rest = cv2.merge([1 - mask * alpha] * 3)
        self.light, self.hole = cv2.add(cv2.multiply(self.light, rest), tint(mask * alpha, color)), cv2.multiply(self.hole, rest)
        return self

    def shine(self, mask, color, strength=1.0):
        self.light = cv2.add(self.light, tint(mask * strength, color))
        return self

    def glow(self, mask, color, size, strength=1.0):
        return self.shine(cv2.GaussianBlur(mask, (0, 0), size), color, strength * GLOW)

    def done(self, cut=True):
        """Ready to use: whole bytes, empty borders cut off"""
        self.light, self.hole = cv2.convertScaleAbs(self.light), cv2.convertScaleAbs(self.hole)
        if cut:
            x, y, w, h = cv2.boundingRect(cv2.max(self.light, 255 - self.hole).max(2))
            self.x, self.y, self.light, self.hole = self.x + x, self.y + y, *(q[y:y + h, x:x + w].copy() for q in (self.light, self.hole))
        return self


def blank(w, h, x=0, y=0):
    """An empty layer to draw on"""
    return Layer(np.zeros((h, w, 3), np.float32), np.full((h, w, 3), 255, np.float32), x, y)


def put(out, layer, x, y, strength=1.0):
    """Lays it on the picture; what is outside the picture is cut off"""
    x, y, (h, w) = int(x) + layer.x, int(y) + layer.y, layer.light.shape[:2]
    a, b, c, d = max(y, 0), min(y + h, out.shape[0]), max(x, 0), min(x + w, out.shape[1])
    if a < b and c < d and strength > 0.01:
        q, light, hole = out[a:b, c:d], layer.light[a - y:b - y, c - x:d - x], layer.hole[a - y:b - y, c - x:d - x]
        if strength > 0.99:
            cv2.multiply(q, hole, dst=q, scale=1 / 255)
            cv2.add(q, light, dst=q)
        else:
            cv2.addWeighted(q, 1 - strength, cv2.add(cv2.multiply(q, hole, scale=1 / 255), light), strength, 0, dst=q)


def over(low, top):
    """One layer out of two: top lies on low"""
    x, y = min(low.x, top.x), min(low.y, top.y)
    w, h = max(q.x + q.light.shape[1] for q in (low, top)) - x, max(q.y + q.light.shape[0] for q in (low, top)) - y
    new = blank(w, h, x, y).done(cut=False)
    for q in (low, top):
        part = slice(q.y - y, q.y - y + q.light.shape[0]), slice(q.x - x, q.x - x + q.light.shape[1])
        new.light[part] = cv2.add(cv2.multiply(new.light[part], q.hole, scale=1 / 255), q.light)
        new.hole[part] = cv2.multiply(new.hole[part], q.hole, scale=1 / 255)
    return new


def solid(layer):
    """A finished layer as one picture with four channels (the last one = how solid): so it can be turned in one go"""
    return cv2.merge([*cv2.split(layer.light), 255 - layer.hole[..., 0]])


def turned(picture, angle, dx=0.0, dy=0.0):
    """Such a square picture turned clockwise (degrees) around its middle and moved by a part of a pixel; a layer again"""
    n = len(picture)
    A = cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), -angle, 1)
    A[:, 2] += dx, dy
    q = cv2.warpAffine(picture, A, (n, n))
    return Layer(cv2.cvtColor(q, cv2.COLOR_BGRA2BGR), cv2.cvtColor(255 - cv2.extractChannel(q, 3), cv2.COLOR_GRAY2BGR))


class Row:
    """Fields that light up one after the other: speedometer, steering, throttle. steps[n] = the whole row with n lit fields"""

    def __init__(self, fields, colors):
        far = 16                                                                  # so far the light shines
        x, y = np.floor(np.vstack(fields).min(0)).astype(int) - far
        w, h = np.ceil(np.vstack(fields).max(0)).astype(int) + far - (x, y)
        dark, edges = shape(w, h, *[p - (x, y) for p in fields]), shape(w, h, *[loop(p) - (x, y) for p in fields], thick=1)
        self.lit, self.steps = [], [blank(w, h, x, y).fill(dark, INK, 0.70).fill(edges, NEON, 0.2).done(cut=False)]
        for p, color in zip(fields, colors):
            (x, y), (x1, y1) = np.floor(p.min(0)).astype(int) - far, np.ceil(p.max(0)).astype(int) + far
            p, w, h = p - (x, y), x1 - x, y1 - y
            m, core = shape(w, h, p), shape(w, h, (p - p.mean(0)) * 0.45 + p.mean(0))
            self.lit.append(blank(w, h, x, y).glow(m, color, 5, 0.75).fill(m, color).fill(core, np.minimum(np.float32(color) + 70, 255), 0.6).done())
            self.steps.append(over(self.steps[-1], self.lit[-1]))

    def put(self, out, x, y, share):
        """share 0 to 1 of the fields is lit, the last one only as bright as it is reached"""
        n = min(max(share, 0.0), 1.0) * len(self.lit)
        put(out, self.steps[int(n)], x, y)
        if n % 1:
            put(out, self.lit[int(n)], x, y, n % 1)


# ---------------------------------------------------------------- letters
@lru_cache(1)
def face():
    """Bahnschrift, the letters of German road signs; every Windows 10 and 11 has them. When there is no such file OpenCV takes its own letters by itself"""
    return cv2.FontFace(os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "bahnschrift.ttf"))


def wide(words, size):
    return cv2.getTextSize((4000, 400), words, (0, 0), face(), size, 700)[2]


@lru_cache(300)
def letters(words, size, color, glow, bare=False):
    """Slanted letters with a soft shadow (bare = without); the middle of the line they stand on is the point (0, 0)"""
    w, h, base = wide(words, size) + 2 * size, int(size * 1.9), int(size * 1.35)
    mask = np.zeros((h, w), np.uint8)
    cv2.putText(mask, words, (size, base), 255, face(), size, 700)
    mask = cv2.warpAffine(mask, np.float32([[1, -0.2, 0.2 * base], [0, 1, 0]]), (w, h)).astype(np.float32) / 255
    layer = blank(w, h, -w // 2, -base)
    if not bare:
        layer.fill(np.minimum(cv2.GaussianBlur(mask, (0, 0), size / 14 + 1) * 2.6, 1), INK, 0.85)
    return (layer.glow(mask, color, size / 7, glow) if glow else layer).fill(mask, color).done()


def write(out, words, x, y, size, color, align="left", glow=0.0):
    """One line of text; y is the line it stands on. Gives its width"""
    w = wide(words, size)
    put(out, letters(words, size, color, glow), x + (0 if align == "center" else w / 2), y)
    return w


@lru_cache(50)
def chip(w, h, fade=False, bad=False):
    """Dark slanted strip with a blue edge on the left; fade = it gets clearer to the right; bad = dark red with a white edge"""
    s = h * 0.3
    strip = shape(w, h, [(s, 0), (w, 0), (w - s, h), (0, h)]) * np.linspace(1, 0.55 if fade else 1, w, dtype=np.float32)
    return blank(w, h).fill(strip, (34, 24, 150) if bad else INK, 0.92 if bad else 0.80).fill(shape(w, h, [(s, 0), (s + 5, 0), (5, h), (0, h)]), ui.WHITE if bad else NEON).done()


@lru_cache(1)
def sign():
    """The sign for trouble: a white triangle with an exclamation mark, 44 x 40"""
    mark = shape(44, 40, [(20, 13), (24, 13), (23.2, 25), (20.8, 25)], [(20.4, 27.5), (23.6, 27.5), (23.6, 31), (20.4, 31)])
    return blank(44, 40).fill(shape(44, 40, [(22, 3), (41, 36), (3, 36)]), ui.WHITE).fill(mark, (20, 16, 120)).done()


# ---------------------------------------------------------------- the instruments
@lru_cache(12)
def flag(k):
    """The waving chequered flag with the neon triangle that points at the line; k = 0 to 11, one wave"""
    w, h = 190, 170
    big, solid = np.zeros((h * 3, w * 3, 3), np.uint8), np.zeros((h * 3, w * 3), np.uint8)
    at = lambda u, v: (30 + 120 * u + 12 * (1 - v), 46 + 74 * v - 24 * u + 8 * math.sin(2 * math.pi * (u - k / 12)) * (0.35 + 0.65 * u))
    for c in range(6):
        bright = 0.84 + 0.16 * math.cos(2 * math.pi * ((c + 0.5) / 6 - k / 12))
        for r in range(4):
            p = [np.round(np.array([at((c + f) / 6, (r + g) / 4) for f, g in ((0, 0), (0.5, 0), (1, 0), (1, 1), (0.5, 1), (0, 1))]) * 3).astype(np.int32)]
            cv2.fillPoly(big, p, [q * bright for q in ((62, 26, 30) if (r + c) % 2 else (255, 252, 246))])
            cv2.fillPoly(solid, p, 255)
    big, solid = (cv2.resize(q, (w, h), interpolation=cv2.INTER_AREA) for q in (big, solid))
    solid, tip = solid.astype(np.float32) / 255, shape(w, h, [(74, 128), (112, 128), (93, 154)])
    return blank(w, h).glow(solid, NEON, 8, 0.6).fill(solid, big).glow(tip, NEON, 6, 0.9).fill(tip, (255, 240, 120)).done()


@lru_cache(1)
def small_flag():
    """For the rim of the round map, 40 x 40"""
    cells = [[(8 + 6 * c, 11 + 6 * r), (14 + 6 * c, 11 + 6 * r), (14 + 6 * c, 17 + 6 * r), (8 + 6 * c, 17 + 6 * r)] for c in range(4) for r in range(3) if (c + r) % 2 == 0]
    return blank(40, 40).fill(shape(40, 40, arc(20, 20, 17)), INK, 0.9).fill(shape(40, 40, arc(20, 20, 17), thick=2), ICE).fill(shape(40, 40, *cells), ui.WHITE).done()


@lru_cache(1)
def strip():
    """The chequered start line for the round map: 6 x 2 fields in the middle of 48 x 48"""
    cells = [np.array([(c, r), (c + 1, r), (c + 1, r + 1), (c, r + 1)]) * 6 + (6, 18) for c in range(6) for r in range(2) if (c + r) % 2]
    return solid(blank(48, 48).fill(shape(48, 48, [(6, 18), (42, 18), (42, 30), (6, 30)]), INK).fill(shape(48, 48, *cells), ui.WHITE).done(cut=False))


@lru_cache(1)
def round_map(size, r, low):
    """Dark glass, the neon rim with the arrow of the car (so far under the middle), and the round window for the lines"""
    m, S = size // 2, size
    disc, rim = shape(S, S, arc(m, m, r)), shape(S, S, arc(m, m, r), thick=3)
    cross = shape(S, S, arc(m, m, r * 0.62), [(m - r, m), (m + r, m)], [(m, m - r), (m, m + r)], thick=1)
    glass = blank(S, S).fill(disc, (56, 36, 20), 0.76).shine(cv2.GaussianBlur(rim, (0, 0), 14) * disc, NEON, 0.5).fill(cross, NEON, 0.16).done(cut=False)
    arrow = np.array([(0, -16), (12, 13), (0, 6), (-12, 13)]) + (m, m + low)
    edge = blank(S, S).glow(rim, NEON, 9, 1.1).glow(rim, NEON, 3, 0.7).fill(rim, (255, 235, 120)).fill(shape(S, S, arc(m, m, r - 7), thick=1), NEON, 0.4)
    edge.glow(shape(S, S, arrow), ui.YELLOW, 7, 0.9).fill(shape(S, S, loop(arrow), thick=4), INK).fill(shape(S, S, arrow), ui.YELLOW)
    return glass, edge.done(), cv2.merge([(shape(S, S, arc(m, m, r - 3)) * 255).astype(np.uint8)] * 3)


@lru_cache(1)
def gauge():
    """The speedometer, 300 x 300: 28 fields that grow around a dial with a neon ring; and the ten figures. Ring and fields go from green over yellow to red"""
    n, x, y, a = 28, 150, 150, 135.0
    step = 270 / n
    fields = [np.vstack([arc(x, y, 104, a + k * step + 1.4, a + (k + 1) * step - 1.4), arc(x, y, 111 + 30 * (k / (n - 1)) ** 1.3, a + (k + 1) * step - 1.4, a + k * step + 1.4)]) for k in range(n)]
    speed = Row(fields, [heat(k / (n - 1)) for k in range(n)])
    disc, ring = shape(300, 300, arc(x, y, 97)), shape(300, 300, arc(x, y, 97), thick=3)
    shine = cv2.GaussianBlur(ring, (0, 0), 10) * 1.3 + cv2.GaussianBlur(ring, (0, 0), 3) * 0.7
    for k in range(n + 1):
        color = np.float32(NEON) + (np.float32(heat(k / n)) - NEON) * min(k / 6, 1)      # blue when it stands
        speed.steps[k] = over(blank(300, 300).fill(disc, INK, 0.80).shine(shine, color, GLOW).fill(ring, color + (255 - color) * 0.35).done(cut=False), speed.steps[k])
    strokes = {"a": ((5, 4), (34, 4)), "b": ((36, 6), (36, 31)), "c": ((36, 36), (36, 61)), "d": ((5, 63), (34, 63)), "e": ((3, 36), (3, 61)), "f": ((3, 6), (3, 31)), "g": ((5, 33.5), (34, 33.5))}
    lean, figures = lambda P: [(px + 16 + (67 - py) * 0.16, py + 12) for px, py in P], {}
    for d, s in SEVEN.items():
        on, off = (shape(80, 92, *[lean(strokes[q]) for q in keys], thick=7) for keys in (s, "abcdefg"))
        figures[d] = blank(80, 92).fill(off, NEON, 0.10).glow(on, NEON, 6, 0.8).fill(on, ICE).done()
    return speed, figures


@lru_cache(1)
def wheel():
    """The steering wheel, 240 x 240"""
    c, S, light = 120, 240, (255, 228, 100)
    rim = lambda r: np.minimum(arc(0, 0, r), (r, r * 0.8)) + c                           # flat at the bottom like in a racing car
    body, hub = np.clip(shape(S, S, rim(84)) - shape(S, S, rim(65)), 0, 1), shape(S, S, arc(c, c, 27), thick=2.5)
    wing, leg = np.array([(-70, -20), (-24, -13), (-24, 13), (-46, 14), (-70, 6)]), np.array([(-14, 20), (-4, 24), (-7, 68), (-22, 68)])
    spokes = [p * (way, 1) + c for p in (wing, leg) for way in (1, -1)]
    grips, top = shape(S, S, arc(c, c, 75, 150, 205), arc(c, c, 75, -25, 30), thick=16), shape(S, S, arc(c, c, 75, 264, 276), thick=18)
    L = blank(S, S).fill(cv2.GaussianBlur(shape(S, S, arc(c, c, 84)), (0, 0), 5), INK, 0.42).glow(shape(S, S, rim(84), thick=2.5), NEON, 8, 0.9)
    L.fill(shape(S, S, *spokes), DEEP, 0.92).fill(shape(S, S, *map(loop, spokes), thick=1.5), NEON, 0.9)
    L.fill(body, DEEP, 0.92).fill(grips * body, (255, 140, 30), 0.85).fill(top * body, ui.YELLOW)
    L.fill(shape(S, S, rim(84), thick=2.5), light).fill(shape(S, S, rim(65), thick=2), NEON)
    L.fill(shape(S, S, arc(c, c, 27)), DEEP).glow(hub, NEON, 4, 0.7).fill(hub, light)
    L.fill(shape(S, S, np.array([(4, -15), (-10, 3), (-1, 3), (-4, 15), (10, -3), (1, -3)]) + c), ui.YELLOW)      # a flash of lightning
    return solid(L.fill(shape(S, S, arc(c - 52, c - 3, 4.5)), ui.RED).fill(shape(S, S, arc(c + 52, c - 3, 4.5)), ui.GREEN).done(cut=False))


@lru_cache(1)
def scales():
    """The fields around the wheel: steering to the right, to the left; the throttle: forwards, backwards"""
    side = lambda k, way: np.vstack([arc(120, 120, 96, 270 + way * (k * 7 + 1), 270 + way * (k * 7 + 6)), arc(120, 120, 108, 270 + way * (k * 7 + 6), 270 + way * (k * 7 + 1))])
    step = lambda k: np.array([(24, 148), (50, 148), (51.6, 139), (25.6, 139)]) + (2.2 * k, -13 * k)
    return (Row([side(k, 1) for k in range(12)], [NEON] * 12), Row([side(k, -1) for k in range(12)], [NEON] * 12),
            Row([step(k) for k in range(10)], [NEON] * 10), Row([step(-1.4 - k) for k in range(3)], [ui.ORANGE] * 3))


@lru_cache(1)
def distance(w):
    """The bar at the top, w long and 14 high: the empty strip, the lit strip (it is cut where the car is), the chequered end, the white notch for the time"""
    lean = lambda x0, x1, y0=0, y1=14: [(x0 + 4 - 0.3 * y0, y0 + 8), (x1 + 4 - 0.3 * y0, y0 + 8), (x1 + 4 - 0.3 * y1, y1 + 8), (x0 + 4 - 0.3 * y1, y1 + 8)]
    W, H = w + 24, 30
    whole, edge = shape(W, H, lean(0, w)), shape(W, H, loop(np.array(lean(0, w))), thick=1)
    empty = blank(W, H, 0, -8).fill(whole, INK, 0.80).fill(edge, NEON, 0.45).done(cut=False)
    lit = blank(W, H, 0, -8).glow(whole, NEON, 4, 0.9).fill(whole, (214, 150, 20), 0.95).fill(shape(W, H, lean(0, w, 2, 6)), (255, 225, 120), 0.75).done(cut=False)
    cells = [lean(5 * c, 5 * c + 5, 14 / 3 * r, 14 / 3 * (r + 1)) for c in range(5) for r in range(3) if (c + r) % 2 == 0]
    end = blank(40, H, 0, -8).fill(shape(40, H, lean(0, 25)), INK).fill(shape(40, H, *cells), ui.WHITE).done(cut=False)
    notch = blank(16, 24, -8, -4).fill(shape(16, 24, [(2, 0), (14, 0), (9.4, 7), (9.4, 24), (6.6, 24), (6.6, 7)]), INK, 0.9).fill(shape(16, 24, [(3.4, 1), (12.6, 1), (8.7, 6.6), (8.7, 23), (7.3, 23), (7.3, 6.6)]), ui.WHITE).done()
    return empty, lit, end, notch


@lru_cache(1)
def small_car():
    """The yellow car from above for that bar, 40 x 20, it looks to the right: dark edge, windows, the black camera box"""
    body = np.vstack([arc(11, 5.5, 3.5, 180, 270), arc(30, 6, 4, 270, 360), arc(30, 14, 4, 0, 90), arc(11, 14.5, 3.5, 90, 180)])
    grown = (body - (20, 10)) * (1.12, 1.24) + (20, 10)
    tyres = [[(x, y), (x + 6, y), (x + 6, y + 3), (x, y + 3)] for x in (10, 25) for y in (0.4, 16.6)]
    car = blank(40, 20, -20, -10).glow(shape(40, 20, body), ui.YELLOW, 3, 0.8).fill(shape(40, 20, grown, *tyres), (22, 16, 16)).fill(shape(40, 20, body), (30, 200, 255))
    return car.fill(shape(40, 20, [(25, 4.4), (28.5, 5.6), (28.5, 14.4), (25, 15.6)]), (60, 42, 34)).fill(shape(40, 20, [(11, 4), (21.5, 4), (21.5, 16), (11, 16)]), (34, 28, 28)).done()

@lru_cache(1)
def plate():
    """The red plate behind the warning, 760 x 270: a parallelogram, its two bands for the stripes, and the stripes (52 longer: they move)"""
    w, h = 760, 270
    box = lambda y0, y1: np.array([(98 - 0.25 * y, y) for y in (y0, y1)] + [(728 - 0.25 * y, y) for y in (y1, y0)])
    whole, edge = shape(w, h, box(35, 235)), shape(w, h, loop(box(35, 235)), thick=4)
    back = blank(w, h).glow(whole, ui.RED, 10, 0.7).fill(whole, (24, 8, 120), 0.74).glow(edge, ui.RED, 4, 0.9).fill(edge, (110, 100, 255)).done()
    bands = [blank(w, 26, 0, y).fill(shape(w, h, box(y, y + 26))[y:y + 26], ui.WHITE).done() for y in (41, 203)]
    slanted = [[(x, 0), (x + 26, 0), (x, 26), (x - 26, 26)] for x in range(0, w + 104, 52)]
    return back, bands, blank(w + 52, 26).fill(np.ones((26, w + 52), np.float32), (14, 5, 44)).fill(shape(w + 52, 26, *slanted), (50, 40, 255)).done().light
