"""The things a driver has around them, for hand_view.py: the racing wheel, the metal plate of the gears with its stick, and the mirror at the top. Only drawing: nothing here steers.
Every picture is drawn once, big, and then only laid over the window."""
import math
from functools import lru_cache

import cv2
import numpy as np

import hand_stick as hs

FINE = 2                                                 # drawn so many times bigger, then made smaller: smooth edges
MIRROR = 512, 24, 256, 144                               # the glass of the mirror: left, top, width, height
GEARS = 1010, 590, 62                                    # the plate: x of the first column, y of the way across (N), and so far from one slot to the next. Small, so that the road can be seen (wish of 29 Dec 2026)
SLOT = 22                                                # so wide is a slot of the plate (pixels)
EDGE = 14                                                # the plate goes on so far beyond its slots
BONES = (0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (5, 9, 10, 11, 12), (9, 13, 14, 15, 16), (13, 17, 18, 19, 20), (0, 17)      # which of the 21 points of a hand belong together


def hand(out, P, ui, thick=3):
    """All 21 points of a hand, joined to fingers. P: pixels"""
    P = np.round(np.asarray(P) * 16).astype(np.int32)
    ways = [P[list(q)] for q in BONES]
    cv2.polylines(out, ways, False, ui.NIGHT, thick + 3, cv2.LINE_AA, 4)
    cv2.polylines(out, ways, False, ui.WHITE, thick, cv2.LINE_AA, 4)
    for x, y in P:
        cv2.circle(out, (int(x), int(y)), int((thick + 1) * 16), ui.NIGHT, -1, cv2.LINE_AA, 4)
        cv2.circle(out, (int(x), int(y)), int(thick * 16), ui.YELLOW, -1, cv2.LINE_AA, 4)


def rounded(x0, y0, x1, y1, r):
    """The corners of a box with round corners"""
    a = np.radians(np.arange(0, 91, 9))
    return np.concatenate([np.stack([cx + r * np.cos(a + math.radians(t)), cy + r * np.sin(a + math.radians(t))], 1) for cx, cy, t in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180))])


class Sheet:
    """A picture with holes: what is drawn on it can be laid over the window"""

    def __init__(self, w, h):
        self.w, self.h = int(w), int(h)
        self.img, self.there = np.zeros((self.h * FINE, self.w * FINE, 3), np.float32), np.zeros((self.h * FINE, self.w * FINE), np.float32)

    def mask(self, draw):
        m = np.zeros(self.there.shape, np.uint8)
        draw(m)
        return m.astype(np.float32) / 255

    def lay(self, m, color, much=1.0, at=None):
        """color: one colour, or a picture as big as the sheet. at: the part of the sheet that m covers, None = all of it"""
        at = at or (slice(None), slice(None))
        m, img, there = m * much, self.img[at], self.there[at]
        img += m[..., None] * (np.asarray(color, np.float32) - img)
        there += m * (1 - there)
        return self

    def part(self, P, more):
        """The part of the sheet around the corners P, and P as OpenCV wants it there. So a small thing costs little"""
        P = np.asarray(P, float) * FINE
        h, w = self.there.shape
        x0, y0 = (int(v) for v in np.clip(P.min(0) - more * FINE - 3, 0, (w - 1, h - 1)))
        x1, y1 = (int(v) for v in np.clip(P.max(0) + more * FINE + 4, (x0 + 1, y0 + 1), (w, h)))
        return (slice(y0, y1), slice(x0, x1)), np.zeros((y1 - y0, x1 - x0), np.uint8), np.round((P - (x0, y0)) * 16).astype(np.int32)

    def area(self, P, color, much=1.0, soft=0):
        at, m, P = self.part(P, 3 * soft)
        cv2.fillPoly(m, [P], 255, cv2.LINE_AA, 4)
        m = cv2.GaussianBlur(m, (0, 0), soft * FINE) if soft else m
        return self.lay(m.astype(np.float32) / 255, np.asarray(color)[at] if np.ndim(color) == 3 else color, much, at)

    def way(self, P, color, thick, closed=False, much=1.0):
        at, m, P = self.part(P, thick)
        cv2.polylines(m, [P], closed, 255, max(int(round(thick * FINE)), 1), cv2.LINE_AA, 4)
        return self.lay(m.astype(np.float32) / 255, color, much, at)

    def done(self):
        """(the picture, how solid every pixel is), ready for over()"""
        size = self.w, self.h
        there = cv2.resize(self.there, size, interpolation=cv2.INTER_AREA)
        img = cv2.resize(self.img * self.there[..., None], size, interpolation=cv2.INTER_AREA) / np.maximum(there, 1e-4)[..., None]
        return np.clip(img, 0, 255).astype(np.uint8), there


def over(out, img, there, x, y):
    """Lays a picture over the window; what lies outside is cut off"""
    x, y = int(round(x)), int(round(y))
    a, b, c, d = max(y, 0), min(y + img.shape[0], out.shape[0]), max(x, 0), min(x + img.shape[1], out.shape[1])
    if a < b and c < d:
        m = there[a - y:b - y, c - x:d - x]
        out[a:b, c:d] = cv2.blendLinear(img[a - y:b - y, c - x:d - x], out[a:b, c:d], m, 1.0 - m)


def bow(r, begin, end, x=0.0, y=0.0):
    a = np.radians(np.arange(begin, end + 1, 3))
    return np.stack([x + r * np.cos(a), y + r * np.sin(a)], 1)


# ---- the steering wheel
@lru_cache(4)
def wheel(R, ui):
    """The wheel of the instruments of the simulator (hud_art.wheel), but big: flat at the bottom like in a racing car, yellow mark at the top, two blue grips, a flash of lightning in the middle"""
    k, c = R / 84, R + 24
    line, light, dark, grip = (240, 200, 50), (255, 228, 100), (122, 58, 24), (240, 130, 30)      # blue, green, red
    rim = lambda r: np.minimum(bow(r * k, 0, 357), (1e9, 0.8 * r * k)) + c
    q = Sheet(2 * c, 2 * c)
    ring = q.mask(lambda m: (cv2.fillPoly(m, [np.round(rim(84) * FINE).astype(np.int32)], 255, cv2.LINE_AA), cv2.fillPoly(m, [np.round(rim(64) * FINE).astype(np.int32)], 0, cv2.LINE_AA)))
    q.lay(cv2.blur(cv2.blur(ring, (10 * FINE, 10 * FINE)), (10 * FINE, 10 * FINE)), (14, 10, 8), 0.6)
    for way in (1, -1):                                  # the spokes, with a button on each
        wing, leg = (np.array(P) * (way * k, k) + c for P in ([(-68, -20), (-24, -13), (-24, 13), (-46, 14), (-68, 6)], [(-14, 20), (-4, 24), (-7, 67), (-22, 67)]))
        for P in (wing, leg):
            q.area(P, dark, 0.95).way(P, line, 1.6, True, 0.9)
        q.area(bow(5 * k, 0, 357, c - way * 52 * k, c - 3 * k), (72, 70, 240) if way > 0 else (90, 215, 80)).way(bow(5 * k, 0, 357, c - way * 52 * k, c - 3 * k), (20, 16, 14), 1.5, True)
    shine = np.linspace(1.35, 0.75, q.there.shape[0], dtype=np.float32)[:, None, None] * np.array(dark, np.float32)
    q.lay(ring, np.broadcast_to(shine, q.img.shape), 0.97)
    for a, b in ((152, 208), (-28, 28)):
        q.way(bow(74 * k, a, b) + c, grip, 15 * k)
        q.way(bow(79 * k, a + 4, b - 4) + c, (255, 180, 90), 1.6 * k)
    q.way(bow(74 * k, 262, 278) + c, ui.YELLOW, 16 * k)
    q.way(rim(84), light, 3, True).way(rim(64), line, 2.4, True)
    q.area(bow(27 * k, 0, 357) + c, dark).way(bow(27 * k, 0, 357) + c, light, 3, True)
    q.area(np.array([(4, -15), (-10, 3), (-1, 3), (-4, 15), (10, -3), (1, -3)]) * k + c, ui.YELLOW)
    return q.done()


def draw_wheel(out, x, y, R, angle, ui):
    """angle: + = to the right, like the hands of a clock (rad)"""
    img, there = wheel(R, ui)
    c = img.shape[0] / 2
    M = cv2.getRotationMatrix2D((c - 0.5, c - 0.5), -math.degrees(angle), 1.0)
    over(out, cv2.warpAffine(img, M, img.shape[1::-1], borderMode=cv2.BORDER_REPLICATE), cv2.warpAffine(there, M, img.shape[1::-1]), x - c, y - c)


# ---- the gears
def lanes():
    """The end of every slot, and how high the way across (N) lies, in pixels of the window"""
    x, y, step = GEARS
    return {gear: (x + step * column, y - step * row) for (column, row), gear in hs.ROWS.items()}, y


@lru_cache(4)
def gate(ui):
    """The metal plate with its slots: 1 3 5 up, 2 4 6 R down, N across. -> picture, how solid, left, top"""
    spots, middle = lanes()
    X, Y = [q[0] for q in spots.values()], [q[1] for q in spots.values()]
    x0, y0, x1, y1 = min(X) - EDGE - SLOT, min(Y) - EDGE - SLOT, max(X) + EDGE + SLOT, max(Y) + EDGE + SLOT
    q = Sheet(x1 - x0 + 40, y1 - y0 + 40)
    move = np.array([20 - x0, 16 - y0])
    whole = rounded(x0, y0, x1, y1, 24) + move
    q.area(whole + (2, 6), (10, 8, 8), 0.5, soft=5)
    h, w = q.there.shape
    grain = cv2.blur(np.random.default_rng(2).normal(0, 1, (h, w)).astype(np.float32), (61 * FINE, 1)) * 60
    metal = np.clip(np.linspace(205, 122, h, dtype=np.float32)[:, None] + grain, 60, 250)[..., None] * np.array([1.0, 0.985, 0.965], np.float32)
    q.area(whole, metal)
    glass = q.there.copy()
    ways = [[(min(X), middle), (max(X), middle)], *[[(x, middle), (x, y)] for x, y in spots.values()]]
    for color, wide in (((242, 240, 236), SLOT + 4), ((26, 21, 19), SLOT)):
        for P in ways:
            q.way(np.array(P) + move, color, wide)
    q.way(whole, (58, 52, 48), 4, True).way(rounded(x0 + 5, y0 + 5, x1 - 5, y1 - 5, 20) + move, (236, 234, 230), 1.4, True)
    img, there = q.done()
    slots = cv2.resize(q.mask(lambda m: [cv2.polylines(m, [np.round((np.array(P) + move) * FINE).astype(np.int32)], False, 255, (SLOT + 4) * FINE, cv2.LINE_AA) for P in ways]), there.shape[::-1], interpolation=cv2.INTER_AREA)
    solid = np.minimum(there, 0.42 + 0.40 * slots) * (cv2.resize(glass, there.shape[::-1]) > 0)      # one still sees the road through the metal
    for name, (x, y) in (*spots.items(), ("N", (min(X), middle))):
        ui.text(img, "R" if name == hs.R else str(name), x + move[0] - 21, y + move[1] + 9, 25, (30, 24, 20), 700, "center")
    marks = cv2.dilate((np.abs(img.astype(int) - (30, 24, 20)).max(2) < 40).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    marks &= cv2.erode((cv2.resize(glass, there.shape[::-1]) > 0.9).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0      # not the shadow around the plate
    solid[marks] = np.maximum(solid[marks], 0.9)         # the numbers are easy to read on any ground
    return img, solid.astype(np.float32), x0 - 20, y0 - 16


def in_slot(stick):
    """Where the knob is. A gear that is in holds it at the end of its slot; in N it goes with the hand"""
    _, middle = lanes()
    first, _, step = GEARS
    if stick.row:
        return first + step * stick.cell[0], middle - step * stick.row
    x = min(max(stick.x, 0.0), 3.0)
    way = min(max(stick.up / hs.INTO, -1.0), 1.0) * 0.4 * step
    if abs(round(x) - x) < 0.3 and abs(way) > 5:         # on its way into a slot
        return first + step * round(x), middle - way
    return first + step * x, middle


@lru_cache(2)
def ball(r, ui):
    """The knob of the stick: black, shiny, with a yellow ring"""
    q = Sheet(2 * r + 24, 2 * r + 24)
    c = r + 12.0
    q.area(bow(r, 0, 357, c + 2, c + 6), (8, 6, 6), 0.6, soft=3)
    for j in np.linspace(1, 0.05, 22):
        q.area(bow(r * j, 0, 357, c - 0.24 * r * (1 - j), c - 0.30 * r * (1 - j)), tuple(a + (b - a) * (1 - j) for a, b in zip((34, 28, 26), (120, 108, 100))))
    q.way(bow(r - 2, 0, 357, c, c), ui.YELLOW, 4, True)
    return q.done()


def knob(out, x, y, words, ui, r=22):
    over(out, *ball(r, ui), x - r - 12, y - r - 12)
    ui.text(out, words, x, y + 0.36 * r, int(1.1 * r), ui.WHITE, 700, "center")


def prepare(R, ui):
    """Draws everything once: that takes a moment, which must not come while somebody drives"""
    wheel(R, ui), gate(ui), ball(22, ui), frame()


# ---- the mirror
@lru_cache(2)
def frame():
    """The black frame, and the light that lies on the glass"""
    x, y, w, h = MIRROR
    q = Sheet(w + 40, h + 40)
    whole, glass = rounded(11, 11, w + 29, h + 29, 28) - 0.0, rounded(20, 20, w + 20, h + 20, 21)
    q.area(whole + (0, 6), (8, 6, 6), 0.5, soft=4).area(whole, (28, 25, 24)).way(whole, (150, 142, 136), 1.6, True)
    img, there = q.done()
    m = cv2.resize(q.mask(lambda k: cv2.fillPoly(k, [np.round(glass * FINE).astype(np.int32)], 255, cv2.LINE_AA)), there.shape[::-1], interpolation=cv2.INTER_AREA)
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    band = np.clip(1 - np.abs((X + 0.9 * Y - 0.32 * w) / 30), 0, 1) * 0.15
    return img, there, m[20:20 + h, 20:20 + w].astype(np.float32), (1.0 - band).astype(np.float32), band.astype(np.float32)


def draw_mirror(out, view, marks, ui):
    """The person as in a mirror, with all points of each hand and a word below it. view: the picture of the laptop's camera, already mirrored, or None = nothing of the person is shown (the film that is saved).
    marks: [(hand_eyes.Place, word)] in shares of the width of that picture"""
    x, y, w, h = MIRROR
    img, there, glass, less, band = frame()
    over(out, img, there, x - 20, y - 20)
    high = h / w if view is None else min(h / w, view.shape[0] / view.shape[1])      # so much of the camera's picture fits, in shares of its width: nearly always all of it
    if view is None:
        part, top = np.full((h, w, 3), (58, 44, 36), np.uint8), 0.0
    else:
        rows = int(high * view.shape[1])
        first = (view.shape[0] - rows) // 2
        part, top = cv2.resize(view[first:first + rows], (w, h), interpolation=cv2.INTER_AREA), first / view.shape[1]
    for q, word in marks:
        hand(part, (q.points - (0, top)) * w, ui, 2)
        wide = cv2.getTextSize((1280, 720), word, (0, 0), ui.SANS, 14, 700)[2] // 2 + 5
        u, v = int(q.x * w), int(((q.points[:, 1].max()) - top) * w) + 20
        u, v = min(max(u, wide + 8), w - wide - 8), min(max(v, 18), h - 8)
        cv2.rectangle(part, (u - wide, v - 14), (u + wide, v + 4), ui.NIGHT, -1)
        ui.text(part, word, u, v, 14, ui.WHITE, 700, "center")
    part = cv2.blendLinear(part, np.full_like(part, 255), less, band)
    over(out, part, glass, x, y)


def draw_things(out, things, ui, y=190):
    """What the car sees, below the mirror: its name and how far away it is, the nearest first. things: [(word, cm)]"""
    things = sorted(things, key=lambda q: q[1])[:3]
    left = 640 - (174 * len(things) - 6) / 2
    for i, (word, cm) in enumerate(things):
        x, far = int(left + 174 * i), "%d cm" % round(max(cm, 0))
        ui.glass(out, x, y, 168, 30, ui.NIGHT, 0.82)
        cv2.rectangle(out, (x, y), (x + 5, y + 29), ui.YELLOW, -1)
        room = 168 - 13 - 14 - cv2.getTextSize((1280, 720), far, (0, 0), ui.SANS, 15, 500)[2]
        wide = cv2.getTextSize((1280, 720), word, (0, 0), ui.SANS, 18, 700)[2]
        ui.text(out, word, x + 13, y + 22, 18 if wide <= room else max(int(18 * room / wide), 9), ui.WHITE, 700)
        ui.text(out, far, x + 160, y + 21, 15, ui.WHITE, 500, "right")