"""A winter village in the mountains: the board lies on a frozen lake; chalets, a chapel, a ski lift, a slalom, firs, snowmen, an igloo and high peaks around it"""
import math
from functools import lru_cache

import numpy as np

from build3d import Builder

SNOW, WHITE = (0.54, 0.635, 0.77), (0.60, 0.67, 0.77)
RED, BLUE, YELLOW, GREEN = (0.70, 0.035, 0.02), (0.02, 0.13, 0.62), (0.88, 0.50, 0.03), (0.03, 0.34, 0.17)
WOOD = [(0.33, 0.165, 0.065), (0.24, 0.105, 0.042), (0.42, 0.235, 0.10), (0.29, 0.13, 0.055)]
PAINT = [RED, BLUE, GREEN, YELLOW, (0.03, 0.36, 0.42)]
METAL = dict(rough=0.4, metal=0.8)
GRID = np.random.default_rng(3).random((256, 256))
DEG = math.pi / 180
polar = lambda r, a: (r * math.cos(a * DEG), r * math.sin(a * DEG))
step = lambda lo, hi, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - lo) / (hi - lo), 0, 1))

# where the houses stand: distance, angle (degrees), width, depth, height of the walls, how much it is turned
HOUSES = [(338, 201, 46, 42, 22, 0.1), (352, 214, 40, 46, 27, -0.15), (330, 228, 50, 40, 21, 0.12), (425, 207, 44, 44, 28, -0.1), (432, 235, 46, 42, 26, 0.2), (346, 243, 40, 42, 24, -0.2), (500, 219, 48, 46, 30, 0.1), (520, 245, 44, 44, 26, 0.0),
          (348, 132, 46, 42, 23, 0.15), (365, 117, 42, 44, 26, -0.2), (440, 126, 48, 44, 29, 0.1), (345, 14, 48, 42, 23, 0.1), (400, 27, 42, 44, 27, -0.15), (455, 8, 44, 44, 28, 0.2), (365, 73, 50, 44, 22, 0.1), (620, 57, 50, 46, 28, 0.0), (610, 98, 46, 46, 30, 0.1)]
CHAPEL = (415, 222)
LIFT = polar(362, 293), polar(930, 343)
PEAKS = [(168, 2650, 700, 760), (150, 2900, 560, 640), (190, 3000, 610, 760), (215, 2700, 560, 700), (238, 2950, 690, 760), (262, 2600, 500, 640), (285, 2900, 640, 720), (308, 2650, 540, 650), (330, 2950, 690, 780), (352, 2700, 520, 660),
         (14, 2900, 620, 760), (38, 2700, 470, 640), (62, 2950, 560, 720), (86, 2650, 520, 660), (108, 2900, 660, 740), (129, 2650, 500, 640)]


def noise(x, y):
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    u, v = x - i, y - j
    u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
    g = lambda a, b: GRID[a % 256, b % 256]
    return (g(i, j) * (1 - u) + g(i + 1, j) * u) * (1 - v) + (g(i, j + 1) * (1 - u) + g(i + 1, j + 1) * u) * v


def fbm(x, y, n=4, ridges=False):
    s, a, t = 0.0, 0.5, 0.0
    for _ in range(n):
        q = noise(x, y)
        s, t = s + a * ((1 - np.abs(2 * q - 1)) ** 1.6 if ridges else q), t + a
        x, y, a = 1.6 * x + 1.2 * y + 5.2, 1.6 * y - 1.2 * x + 9.1, a * 0.5
    return s / t


def shore(x, y):
    """How far it is to the edge of the lake (cm): below 0 on the ice. A long arm of the lake leads to the highest peak"""
    r, a = np.hypot(x, y), np.arctan2(y, x)
    pond = r - 262 - 9 * np.sin(3 * a + 1) - 6 * np.sin(7 * a) - 4 * np.sin(13 * a + 2)
    c, s = math.cos(168 * DEG), math.sin(168 * DEG)
    along, side = x * c + y * s, -x * s + y * c
    arm = np.hypot(np.maximum(along - 1050, 0), side + 26 * np.sin(along / 130)) - 62 - 0.035 * along
    arm = np.where(along < 100, 1e3, arm)
    k = np.clip(0.5 + 0.5 * (arm - pond) / 45, 0, 1)
    return arm * (1 - k) + pond * k - 45 * k * (1 - k)


def piste(x, y):
    """0 to 1: the ski slope with the slalom, that comes down to the lake"""
    r, a = np.hypot(x, y), np.arctan2(y, x) / DEG % 360
    side = (a - 325 - 5 * np.sin(r / 120)) * DEG * r
    return step(118, 44, np.abs(side)) * step(255, 285, r) * step(1010, 960, r)


def hills(x, y):
    """The height of the ground, without the places for the houses"""
    r, e = np.hypot(x, y), shore(x, y)
    rise = np.maximum(e, 0)
    p = piste(x, y)
    bank = np.where(e > 0, 5.0 * (1 - np.exp(-rise / 9)), np.maximum(0.55 * e, -6))
    soft = step(10, 330, rise)
    z = bank + 0.055 * rise * step(0, 160, rise) + soft * ((fbm(x / 210, y / 210, 3) - 0.25) * 120 * step(150, 900, r) * (1 - 0.7 * p) + (fbm(x / 46 + 9, y / 46, 2) - 0.5) * 13 * (1 - p)) + p * (26 * soft + 0.11 * np.clip(rise - 60, 0, 700))
    out = step(880, 1700, r)
    z = z + out * (fbm(x / 420 + 3, y / 420, 5, True) - 0.12) * 235 * step(20, 300, rise)
    if r.max() < 1750:                                                # the peaks are further away
        return z
    w = np.stack([fbm(x / 260 + 20, y / 260, 4) - 0.5, fbm(x / 260, y / 260 + 40, 4) - 0.5]) * 300
    rough = fbm(x / 330 + 50, y / 330, 6, True)
    for a, d, h, wide in PEAKS:
        px, py = polar(d, a)
        q = np.clip(1 - np.hypot(x + w[0] - px, y + w[1] - py) / wide, 0, 1)
        z = np.maximum(z, h * (0.62 * q ** 1.25 + 0.38 * q ** 0.8 * (0.35 + rough)) * 1.06)
    return z


def ground(x, y):
    """The height of the ground: hills with a flat place under every house"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    z = hills(x, y)
    if np.hypot(x, y).min() < 1100:
        for ((px, py), size), high in zip(PADS, flat()):
            k = step(size + 16, size, np.hypot(x - px, y - py))
            z = z * (1 - k) + k * high
    return z


@lru_cache(None)
def flat():
    return [float(hills(np.array(px), np.array(py))) for (px, py), _ in PADS]


PADS = [(polar(r, a), 0.62 * max(w, d)) for r, a, w, d, _, _ in HOUSES] + [(polar(*CHAPEL), 27), (LIFT[0], 30), (LIFT[1], 28)]


def land(b, rings, n):
    """The ground as a net of rings round the middle"""
    a = np.linspace(0, 2 * math.pi, n + 1)
    r, a = np.meshgrid(rings, a, indexing="ij")
    x, y = r * np.cos(a), r * np.sin(a)
    z, e = ground(x, y), 3.0 if rings[-1] <= 1000 else 11.0
    N = np.stack([ground(x - e, y) - ground(x + e, y), ground(x, y - e) - ground(x, y + e), np.full_like(z, 2 * e)], 2)
    m = n + 1
    g = np.arange(len(rings) * m).reshape(len(rings), m)[:-1, :-1].ravel()
    I = np.concatenate([np.stack([g, g + m, g + m + 1], 1), np.stack([g, g + m + 1, g + 1], 1)])
    I = I[(z.ravel()[I] > -1.5).any(1)]
    sky = np.ones_like(z)                                             # hollows see less of the sky
    for q in (12, 45) if e < 5 else (60, 180):
        mean = sum(ground(x + q * math.cos(t), y + q * math.sin(t)) for t in np.arange(6) * math.pi / 3) / 6
        sky -= np.clip((mean - z) / q, -0.1, 0.5) * 0.7
    b.add(np.stack([x, y, z], 2).reshape(-1, 3), N.reshape(-1, 3), I, SNOW, rough=0.85, pattern=34, shade=np.clip(sky, 0.45, 1.1).ravel())
    s, lit = np.array(SUN) / np.linalg.norm(SUN), np.ones_like(z)
    if e > 5:                                                        # mountains throw shadows on each other: this is worked out here
        for t in np.geomspace(35, 1100, 16):
            lit = np.minimum(lit, 1 - step(-0.03 * t, 0.05 * t, ground(x + s[0] * t, y + s[1] * t) - z - s[2] * t))
    b.v[-1]["stuff"][:, 3] = np.round(255 * lit).ravel()
    b.v[-1]["color"][:, 3] = np.round(255 * piste(x, y)).ravel()


SUN = (0.55, 0.62, 0.50)


def fir(b, x, y, z, h, fine=True):
    """A fir under snow: skirts of branches with points; red of the colour = how much snow lies there"""
    r, n, layers = b.rng, 10 if fine else 5, 5 if fine else 3
    P, C, I, N = [], [], [], []
    wide, lean = h * r.uniform(0.23, 0.29), r.normal(size=2) * 0.02 * h
    green, a0 = r.uniform(0.2, 0.9), r.uniform(0, 6)
    rows = ((0.05, 1.0, 1.0), (0.58, 0.42, 0.88), (1.0, 0.0, 0.28), (0.45, 0.10, 0.0)) if fine else ((0.0, 1.0, 1.0), (0.62, 0.40, 0.72), (1.0, 0.0, 0.06))
    for k in range(layers):
        t = k / (layers - 1 + 0.35)
        lo, tall, R = h * (0.10 + 0.78 * t), h * (0.30 - 0.12 * t) * (1 if fine else 1.55), wide * (1 - 0.86 * t)
        a = a0 + k * 1.3 + np.arange(n + 1) * 2 * math.pi / n
        jag = np.r_[r.uniform(0.80, 1.14, n), 0]
        jag[-1] = jag[0]
        base = sum(len(q) for q in P)
        for f, up, white in rows:
            q = R * f * (1 + (jag - 1) * f)
            c, s = np.cos(a), np.sin(a)
            P.append(np.stack([x + q * c + lean[0] * t, y + q * s + lean[1] * t, z + lo + tall * up - (jag - 0.97) * f * R * 0.55], 1))
            N.append(np.stack([c, s, np.full(n + 1, 0.55 if white > 0 else -0.8)], 1))
            C.append(np.stack([np.full(n + 1, white), np.full(n + 1, green), np.zeros(n + 1)], 1))
        for j in range(len(rows) - 1):
            g = base + j * (n + 1) + np.arange(n)
            I += [np.stack([g, g + 1, g + n + 2], 1), np.stack([g, g + n + 2, g + n + 1], 1)]
    P = np.concatenate(P)
    b.add(P, np.concatenate(N), np.concatenate(I), np.concatenate(C), rough=0.9, pattern=35, id=0, shade=0.45 + 0.55 * np.clip((P[:, 2] - z) / h * 1.6, 0, 1))
    b.lathe((x, y, z - 2), [(h * 0.03, 0), (h * 0.022, h * 0.2)], (0.10, 0.06, 0.035), 7 if fine else 4, rough=0.9)


class Spot:
    """A place on the ground with its own directions: u to its front, v to its left, z up"""

    def __init__(self, b, x, y, z, turn):
        self.b, self.o, self.turn = b, (x, y, z), turn

    def __call__(self, *p):
        return Builder.turned(np.atleast_2d(np.asarray(p, float)), self.o, self.turn)[0]

    def box(self, p, size, color, **k):
        self.b.box(self(*p), size, color, self.turn, **k)

    def bar(self, p, q, r, color, n=6, **k):
        self.b.bar(self(*p), self(*q), r, color, n, **k)

    def face(self, P, color, **k):
        """A flat piece with any number of corners (no hollows)"""
        P = np.array([self(*p) for p in P])
        n = np.cross(P[1] - P[0], P[2] - P[0])
        self.b.add(P, np.tile(n, (len(P), 1)), [(0, i, i + 1) for i in range(1, len(P) - 1)], color, **k)

    def slab(self, low, high, a, e, color, **k):
        """A thick bent plate: low and high = its lower and its upper line [(v, z)], from u = a to u = e"""
        low, high = np.asarray(low, float), np.asarray(high, float)
        for line, sign in ((low, -1), (high, 1)):
            t = np.gradient(line, axis=0)
            N = np.stack([np.zeros(len(t)), -t[:, 1] * sign, t[:, 0] * sign], 1)
            P = np.concatenate([np.column_stack([np.full(len(line), u), line]) for u in (a, e)])
            m, g = len(line), np.arange(len(line) - 1)
            self.b.add(Builder.turned(P, self.o, self.turn), Builder.turned(np.vstack([N, N]), (0, 0, 0), self.turn), np.concatenate([np.stack([g, g + 1, g + m + 1], 1), np.stack([g, g + m + 1, g + m], 1)]), color, **k)
        for u, sign in ((a, -1), (e, 1)):
            for i in range(len(low) - 1):
                P = [(u, *low[i]), (u, *low[i + 1]), (u, *high[i + 1]), (u, *high[i])]
                self.face(P if sign > 0 else P[::-1], color, **k)
        for i in (0, -1):
            self.face([(a, *low[i]), (e, *low[i]), (e, *high[i]), (a, *high[i])][::1 if i else -1], color, **k)


def snow_line(half, top, eave, thick):
    """The lower and the upper line of the snow on a roof with two sides: thick and round at the eaves"""
    v = np.array([-1, -0.97, -0.90, -0.75, -0.5, -0.25, -0.08, 0, 0.08, 0.25, 0.5, 0.75, 0.90, 0.97, 1])
    line = lambda t: eave + (top - eave) * (1 - np.abs(t))
    puff = np.array([0.15, 0.62, 0.92, 1.0, 1.0, 0.95, 0.80, 0.72])
    return np.column_stack([v * half, line(v)]), np.column_stack([v * half * 1.01, line(v) + thick * np.r_[puff, puff[-2::-1]]])


def window(s, u, v, z, w, h, paint, lit=True, side=False):
    """A window with warm light, a cross of wood, a white frame, coloured shutters and snow on its sill. side: on a wall that looks to v instead of u"""
    k = 1 if u > 0 or side else -1
    at = (lambda o, q, up: (q + v, (u + o) if u > 0 else (u - o), z + up)) if side else (lambda o, q, up: (u + k * o, v + q, z + up))
    plate = lambda o, q, up, wide, tall, color, **o2: s.face([at(o, q - wide / 2, up), at(o, q + wide / 2, up), at(o, q + wide / 2, up + tall), at(o, q - wide / 2, up + tall)], color, **o2)
    plate(0.25, 0, -0.5, w + 1.0, h + 1.0, (0.70, 0.66, 0.58))
    plate(0.35, 0, 0, w, h, (2.9, 1.55, 0.50) if lit else (0.03, 0.045, 0.06), pattern=255 if lit else 0, rough=0.1, coat=1.0)
    for q, up, wide, tall in ((0, 0, 0.45, h), (0, h * 0.55, w, 0.4)):
        plate(0.45, q, up, wide, tall, (0.55, 0.50, 0.42))
    for q in (-1, 1):
        plate(0.4, q * (w * 0.5 + 0.55 + w * 0.22), -0.3, w * 0.42, h + 0.6, paint, rough=0.6)
    a, e = at(0.1, -w * 0.62, -1.0), at(1.3, w * 0.62, -0.2)
    s.bar(((a[0] + e[0]) / 2, a[1], a[2]) if not side else (a[0], (a[1] + e[1]) / 2, a[2]), ((a[0] + e[0]) / 2, e[1], a[2]) if not side else (e[0], (a[1] + e[1]) / 2, a[2]), 0.62, WHITE, 6, rough=0.9)


def chalet(b, x, y, w, d, h, turn):
    """A wooden house under a thick roof of snow. Its front with the gable looks to turn"""
    r = b.rng
    s, wood, paint = Spot(b, x, y, float(ground(x, y)) - 1, turn), np.array(WOOD[r.integers(len(WOOD))]) * r.uniform(0.9, 1.15), PAINT[r.integers(len(PAINT))]
    top, half, eave = h + w * 0.37, w / 2 + 6.5, h - 6.5 * 0.74 + 0.4
    plank = dict(rough=0.8, pattern=35, id=1)
    s.box((0, 0, -4), (d + 1.6, w + 1.6, 10), (0.30, 0.29, 0.28), pattern=22, rough=0.9)            # walls of stone below, of wood above
    s.box((0, 0, 6), (d, w, h - 6), wood, **plank)
    for u in (-d / 2, d / 2):
        s.face([(u, -w / 2, h), (u, w / 2, h), (u, 0, top)][::1 if u > 0 else -1], wood * 1.12, **plank)
    v = np.array([-1, -0.5, 0, 0.5, 1.0])
    s.slab(np.column_stack([v * half, eave + (top - eave) * (1 - abs(v)) - 0.1]), np.column_stack([v * half, eave + (top - eave) * (1 - abs(v)) + 1.1]), -d / 2 - 4, d / 2 + 7, wood * 0.62, rough=0.8)
    low, high = snow_line(half + 0.4, top + 1.1, eave + 1.1, r.uniform(4.0, 5.4))
    s.slab(low, high, -d / 2 - 4.4, d / 2 + 7.5, WHITE, rough=0.9, pattern=24, shade=1.0)
    for q in np.arange(-d / 2 - 3, d / 2 + 7, 2.1):                                                  # icicles
        for side in (-1, 1):
            if r.random() < 0.55:
                p, tall = s(q, side * (half - 0.3), eave + 0.6), r.uniform(1.2, 4.2)
                b.lathe(p - (0, 0, tall), [(0.02, 0), (0.34, tall)], (0.45, 0.66, 0.80), 5, rough=0.1, coat=1.0)
    for v0, k in ((-1, 1), (1, 1)):                                                                 # a string of warm lamps along the gable
        for t in np.linspace(0.06, 0.94, 7):
            b.ball(s(d / 2 + 7.7, v0 * half * t, eave + (top - eave) * (1 - t) - 0.5), 0.62, (4.6, 2.5, 0.7), 6, pattern=255)
    for v0, z in ((-0.27 * w, 8.5), (0.27 * w, 8.5)) if h < 25 else ((-0.27 * w, 8.0), (0.27 * w, 8.0), (-0.27 * w, 18.6), (0, 18.6), (0.27 * w, 18.6)):
        window(s, d / 2, v0, z, 5.6, 5.8, paint, r.random() < 0.85)
    window(s, d / 2, 0, h + 1.2, 5.2, 5.2, paint)
    for side in (-1, 1):
        for q in (-0.27 * d, 0.05 * d, 0.32 * d):
            window(s, side * w / 2, q, 9.5, 5.0, 5.4, paint, r.random() < 0.7, side=True)
        window(s, -d / 2, side * w * 0.24, 9.5, 5.2, 5.4, paint, r.random() < 0.6)
    s.box((d / 2 + 0.3, 0, 0), (1.0, 6.4, 13.5), (0.62, 0.58, 0.50))                                # the door with a wreath
    s.box((d / 2 + 0.6, 0, 0), (1.0, 5.0, 12.4), paint, rough=0.5)
    p = s(d / 2 + 1.5, 0, 8.6)
    for t in np.arange(8) * math.pi / 4:
        b.ball(p + np.array((-math.sin(turn) * math.cos(t), math.cos(turn) * math.cos(t), math.sin(t))) * 1.25, 0.6, (0.03, 0.17, 0.05) if t else RED, 6)
    floor = h - 1.6 if h < 25 else 15.4                                                              # a balcony
    s.box((d / 2 + 2.9, 0, floor), (5.8, w + 1, 1.0), wood * 0.7, bottom=True, rough=0.8)
    s.bar((d / 2 + 5.4, -w / 2, floor + 5.0), (d / 2 + 5.4, w / 2, floor + 5.0), 0.55, wood * 1.25, rough=0.8)
    s.bar((d / 2 + 5.4, -w / 2, floor + 5.6), (d / 2 + 5.4, w / 2, floor + 5.6), 0.65, WHITE, rough=0.9)
    for v0 in np.linspace(-w / 2, w / 2, int(w / 2.6)):
        s.box((d / 2 + 5.4, v0, floor + 0.8), (0.4, 1.35, 4.0), wood * 1.1, rough=0.8)
    for side in (-1, 1):
        s.bar((d / 2 + 5.0, side * (w / 2 - 1), 0), (d / 2 + 5.0, side * (w / 2 - 1), eave + 5), 0.8, wood * 0.75)
    u, v0 = -d * 0.18, w * 0.22                                                                      # the chimney
    s.box((u, v0, h), (5, 5, top - h + 5.5), (0.34, 0.31, 0.29), pattern=22, rough=0.9)
    b.ball(s(u, v0, top + 5.6), 4.0, WHITE, 10, squash=0.5, rough=0.9, shade=1.0)
    if r.random() < 0.8:                                                                             # a heap of firewood at the wall
        for i in range(4):
            for j in range(5 - i):
                s.bar((-d * 0.05 + 2.2 * j + 1.1 * i, w / 2 + 0.6, 1.4 + 1.9 * i), (-d * 0.05 + 2.2 * j + 1.1 * i, w / 2 + 5, 1.4 + 1.9 * i), 1.05, (0.46, 0.29, 0.14), 7, rough=0.9)


def chapel(b, x, y, turn):
    """A small white chapel with a pointed tower"""
    s = Spot(b, x, y, float(ground(x, y)) - 1, turn)
    wall = (0.74, 0.66, 0.52)
    s.box((-6, 0, -3), (44, 26, 25), wall, pattern=4, rough=0.9)
    s.face([(16, -13, 22), (16, 13, 22), (16, 0, 38)], wall, rough=0.9)
    low, high = snow_line(17, 39, 18, 4.5)
    s.slab(low, high, -31, 14, WHITE, rough=0.9, pattern=24, shade=1.0)
    s.box((20, 0, -3), (15, 15, 63), wall, pattern=4, rough=0.9)
    s.box((20, 0, 44), (16.6, 16.6, 1.4), (0.46, 0.10, 0.05), bottom=True)
    s.box((20, 0, 60), (18, 18, 1.6), (0.46, 0.10, 0.05), bottom=True)
    p = s(20, 0, 61)
    b.lathe(p, [(13.6, 0), (10.5, 5), (5.5, 21), (2.4, 38), (0.1, 54)], (0.05, 0.30, 0.27), 4, smooth=False, turn=turn + math.pi / 4, rough=0.5)
    for k in range(3):
        b.lathe(p + (0, 0, 0.4 + 15 * k), [(13.9 - 3.9 * k, 0), (10.7 - 3.2 * k, 5.4), (8.6 - 3.0 * k, 9.5 - k)], WHITE, 4, smooth=False, turn=turn + math.pi / 4, rough=0.9, shade=1.0)
    b.bar(p + (0, 0, 53), p + (0, 0, 64), 0.5, (0.85, 0.55, 0.12), 6, **METAL)
    b.ball(p + (0, 0, 55), 1.4, (0.85, 0.55, 0.12), 10, **METAL)
    b.ball(p + (0, 0, 64), 1.0, (0.85, 0.55, 0.12), 10, **METAL)
    dial = [(27.7, 4.6 * math.cos(t), 37 + 4.6 * math.sin(t)) for t in np.arange(20) * math.pi / 10]
    s.face(dial, (0.80, 0.78, 0.70))
    s.bar((27.9, 0, 37), (27.9, 2.4, 39), 0.4, (0.02, 0.02, 0.02), 5)
    s.bar((27.9, 0, 37), (27.9, -0.6, 41), 0.3, (0.02, 0.02, 0.02), 5)
    s.face([(27.8, -2.6, 48), (27.8, 2.6, 48), (27.8, 2.6, 55), (27.8, 0, 57.4), (27.8, -2.6, 55)], (3.0, 1.7, 0.6), pattern=255)
    s.face([(27.8, -3, 1), (27.8, 3, 1), (27.8, 3, 10), (27.8, 0, 13), (27.8, -3, 10)], (0.20, 0.09, 0.04))
    for side in (-1, 1):
        for u in (-20, -9, 2):
            s.face([(u - 1.8, side * 13.2, 7), (u + 1.8, side * 13.2, 7), (u + 1.8, side * 13.2, 14), (u, side * 13.2, 16.6), (u - 1.8, side * 13.2, 14)], (2.6, 1.4, 0.5), pattern=255)


def cabin(b, p, turn, color):
    """A cabin of the ski lift that hangs from p"""
    s = Spot(b, *p, turn)
    s.bar((0, 0, 0.3), (0, 0, -7), 0.55, (0.20, 0.21, 0.23), 6, **METAL)
    s.box((0, 0, -0.4), (5, 1.4, 1.6), (0.20, 0.21, 0.23), bottom=True, **METAL)
    s.box((0, 0, -22), (15, 11.5, 5.8), color, taper=1.08, bottom=True, rough=0.3, coat=0.8)
    s.box((0, 0, -16.2), (15.6, 12.0, 6.0), (0.05, 0.09, 0.13), taper=0.97, rough=0.08, coat=1.0)
    for u in (-7.6, 0, 7.6):
        for v in (-5.8, 5.8):
            s.bar((u, v, -16.4), (u * 0.97, v * 0.97, -10), 0.55, color, 5, rough=0.3)
    s.box((0, 0, -10.4), (16, 12.4, 1.8), color, bottom=True, taper=0.92, rough=0.3, coat=0.8)
    s.box((0, 0, -8.7), (14.6, 11.2, 1.7), WHITE, taper=0.8, rough=0.9)
    s.box((0, 0, -18.6), (16.0, 12.6, 1.0), (0.85, 0.85, 0.82), bottom=True, rough=0.4)
    for v in (-6.8, 6.8):
        s.bar((-6, v, -21.5), (6, v, -21.5), 0.35, (0.5, 0.5, 0.5), 5, **METAL)


def lift(b):
    """Two stations, high posts, two ropes and the cabins that hang on them"""
    A, B = (np.array(q) for q in LIFT)
    d = (B - A) / np.linalg.norm(B - A)
    side, turn, long = np.array((-d[1], d[0])), math.atan2(d[1], d[0]), float(np.linalg.norm(B - A))
    at = [0.0, 95, 225, 355, 480, long]
    tops = []
    for i, t in enumerate(at):
        x, y = A + d * t
        g = float(ground(x, y))
        tall = 31 if i in (0, 5) else 62
        tops.append(g + tall)
        if i in (0, 5):
            s = Spot(b, x, y, g - 1, turn)
            for u in (-17, 17):
                for v in (-15, 15):
                    s.box((u, v, -3), (4, 4, 40), (0.30, 0.29, 0.28), pattern=22, rough=0.9)
            s.box((-17 if i == 0 else 17, 0, -3), (3, 32, 38), WOOD[0], pattern=35, id=1, rough=0.8)
            s.box((0, 0, 35), (46, 44, 2.0), WOOD[1], bottom=True, rough=0.8)
            low, high = snow_line(23.5, 47, 37, 5.0)
            s.slab(low, high, -24.5, 24.5, WHITE, rough=0.9, pattern=24, shade=1.0)
            b.cylinder(s(0, 0, tall - 0.6), 12.5, 1.6, YELLOW, 24, rough=0.4)
            s.box((24.2 if i else -24.2, 0, 33), (0.8, 30, 7), RED, rough=0.5)
            for u in (-10, 0, 10):
                b.ball(s(u, 0, 34), 1.0, (4.6, 2.5, 0.7), 8, pattern=255)
        else:
            s = Spot(b, x, y, g - 2, turn)
            b.lathe(s(0, 0, 0), [(3.4, 0), (1.7, tall + 1)], (0.36, 0.40, 0.45), 12, **METAL)
            b.cylinder(s(0, 0, 0), 5.2, 4.5, (0.40, 0.40, 0.40), 14, rough=0.9)
            s.box((0, 0, tall + 0.4), (2.6, 30, 2.0), YELLOW, bottom=True, rough=0.4)
            s.box((0, 0, tall + 2.4), (3.0, 29, 1.3), WHITE, taper=0.8, rough=0.9)
            for v in (-13, 13):
                s.box((0, v, tall - 0.3), (13, 1.5, 1.6), (0.10, 0.11, 0.12), bottom=True, **METAL)
                for u in np.linspace(-5, 5, 5):
                    s.bar((u, v - 0.9, tall + 0.2), (u, v + 0.9, tall + 0.2), 1.0, (0.05, 0.05, 0.05), 8)
    n, k = 0, 0
    for i in range(5):
        a, e = at[i], at[i + 1]
        hang = 0.035 * (e - a)
        rope = lambda t: tops[i] + (tops[i + 1] - tops[i]) * t - 4 * hang * t * (1 - t)
        for v in (-12.4, 12.4):
            dot = [np.array((*(A + d * (a + (e - a) * t) + side * v), rope(t))) for t in np.linspace(0, 1, 9)]
            for p, q in zip(dot, dot[1:]):
                b.bar(p, q, 0.34, (0.05, 0.055, 0.06), 5, rough=0.5)
        for t in np.arange(a - a % 62 + 62, e, 62):
            f = (t - a) / (e - a)
            if min(t - a, e - t) < 11 or t < 24:
                continue
            for v in (-12.4, 12.4):
                n += 1
                x, y = A + d * (t + (18 if v > 0 and e - t > 30 else 0)) + side * v
                f2 = (t + (18 if v > 0 and e - t > 30 else 0) - a) / (e - a)
                cabin(b, (x, y, rope(f2)), turn, PAINT[(n * 2 + n // 3) % 4])


def flag(s, u, v, z, color, kind, big=1.0):
    """A piece of cloth on a pole. Red ones are pointed, blue ones square with a white stripe: nobody needs the colour to tell them apart"""
    if kind:
        s.face([(u, v, z), (u, v + 9 * big, z), (u, v + 9 * big, z + 7 * big), (u, v, z + 7 * big)], color, rough=0.8, shade=1.0)
        for o in (-0.15, 0.15):
            s.face([(u + o, v, z + 2.6 * big), (u + o, v + 9 * big, z + 2.6 * big), (u + o, v + 9 * big, z + 4.4 * big), (u + o, v, z + 4.4 * big)], (0.80, 0.80, 0.78), rough=0.8, shade=1.0)
    else:
        s.face([(u, v, z - 1 * big), (u, v + 11 * big, z + 3.2 * big), (u, v, z + 7.4 * big)], color, rough=0.8, shade=1.0)


def slalom(b):
    """Gates on the ski slope, in turn left and right, and a gate over the finish"""
    for i, r in enumerate(np.arange(345, 900, 46)):
        a = 325 + 5 * math.sin(r / 120) + (1 if i % 2 else -1) * 17 / r / DEG
        x, y = polar(r, a)
        s = Spot(b, x, y, 0, a * DEG + math.pi)
        color = RED if i % 2 else BLUE
        for v in (-9, 9):
            p = s(0, v, 0)
            g = float(ground(p[0], p[1])) - 0.5
            b.bar((*p[:2], g), (*p[:2], g + 17), 0.62, color, 7, rough=0.4)
            b.ball((*p[:2], g + 17), 0.8, WHITE, 8)
            flag(s, 0, v if v < 0 else v - 0.01, g + 9.5, color, i % 2 == 0, 0.85)
    r, a = 300, 325 + 5 * math.sin(2.5)
    x, y = polar(r, a)
    s = Spot(b, x, y, float(ground(x, y)) - 1, a * DEG + math.pi)
    for v in (-32, 32):
        s.box((0, v, 0), (5, 5, 34), RED if v < 0 else BLUE, rough=0.5, coat=0.4)
        for z in (8, 20):
            s.box((0, v, z), (5.3, 5.3, 4), (0.80, 0.80, 0.78), rough=0.5)
        b.ball(s(0, v, 38), 4.2, WHITE, 14, squash=0.8, rough=0.9)
    s.box((0, 0, 26), (3, 60, 9), (0.80, 0.80, 0.78), bottom=True, rough=0.6)
    for i in range(20):                                                                              # squares, black and white
        for j in range(3):
            if (i + j) % 2:
                s.box((0, -28.5 + 3 * i, 26 + 3 * j), (3.3, 3, 3), (0.015, 0.015, 0.02), rough=0.6, bottom=True)
    s.box((0, 0, 35), (4.4, 61, 2.4), WHITE, taper=0.94, rough=0.9, pattern=24)


def snowman(b, x, y, h, scarf, hat, look):
    z = float(ground(x, y)) - 0.6
    d, q = np.array((math.cos(look), math.sin(look), 0)), np.array((-math.sin(look), math.cos(look), 0))
    at = lambda f, s_, up: np.array((x, y, z)) + h * (f * d + s_ * q + np.array((0, 0, up)))
    skin = dict(rough=0.9, pattern=24)
    for up, r in ((0.21, 0.25), (0.53, 0.185), (0.78, 0.135)):
        b.ball(at(0, 0, up), r * h, WHITE, 20, bumps=0.02, **skin)
    b.bar(at(0.12, 0, 0.785), at(0.21, 0, 0.78), 0.024 * h, (0.90, 0.28, 0.02), 7)
    b.lathe(at(0.2, 0, 0.78) - (0, 0, 0.0), [(0.024 * h, 0), (0, 0.01)], (0.90, 0.28, 0.02), 6)
    b.bar(at(0.21, 0, 0.78), at(0.30, 0, 0.77), 0.013 * h, (0.90, 0.28, 0.02), 6)
    coal = (0.012, 0.012, 0.014)
    for s_ in (-0.05, 0.05):
        b.ball(at(0.120, s_, 0.825), 0.019 * h, coal, 8)
    for t in (-0.06, -0.035, 0, 0.035, 0.06):
        b.ball(at(0.124, t, 0.735 + 5 * t * t), 0.011 * h, coal, 6)
    for up in (0.47, 0.55, 0.62):
        b.ball(at(0.183 - abs(up - 0.53) * 0.25, 0, up), 0.02 * h, coal, 8)
    b.lathe(at(0, 0, 0.655), [(0.13 * h, 0), (0.155 * h, 0.025 * h), (0.125 * h, 0.055 * h)], scarf, 18, rough=0.9)
    b.quad([at(0.13, 0.05, 0.68), at(0.13, 0.11, 0.68), at(0.22, 0.13, 0.44), at(0.22, 0.06, 0.44)], scarf, rough=0.9)
    for k in (-1, 1):
        a, e = at(0, k * 0.15, 0.56), at(0.08, k * 0.42, 0.70 if k > 0 else 0.60)
        b.bar(a, e, 0.012 * h, (0.13, 0.07, 0.03), 5)
        b.bar(a + (e - a) * 0.75, e + (0, 0, 0.07 * h), 0.008 * h, (0.13, 0.07, 0.03), 5)
    if hat:                                                                                          # a high hat, or a woollen one
        b.cylinder(at(0, 0, 0.88), 0.16 * h, 0.02 * h, (0.02, 0.02, 0.025), 18, rough=0.6)
        b.cylinder(at(0, 0, 0.90), 0.10 * h, 0.17 * h, (0.02, 0.02, 0.025), 18, rough=0.6)
        b.lathe(at(0, 0, 0.90), [(0.104 * h, 0), (0.104 * h, 0.04 * h)], scarf, 18, rough=0.8)
    else:
        b.lathe(at(0, 0, 0.84), [(0.136 * h, 0), (0.138 * h, 0.045 * h), (0.115 * h, 0.10 * h), (0.05 * h, 0.155 * h), (0, 0.165 * h)], scarf, 18, rough=0.95)
        b.lathe(at(0, 0, 0.835), [(0.145 * h, 0), (0.15 * h, 0.025 * h), (0.14 * h, 0.05 * h)], WHITE, 18, rough=0.95)
        b.ball(at(0, 0, 1.02), 0.045 * h, WHITE, 10)


def igloo(b, x, y, r, look):
    s = Spot(b, x, y, float(ground(x, y)) - 1, look)
    a = np.linspace(0, math.pi / 2, 12)
    b.lathe(s(0, 0, 0), np.column_stack([r * np.cos(a), r * 0.92 * np.sin(a)]), WHITE, 36, rough=0.8, pattern=35, id=3)
    t = np.linspace(0, math.pi, 13)
    arch = lambda q: np.column_stack([-q * np.cos(t), q * np.sin(t) * 1.05])
    s.slab(arch(r * 0.34), arch(r * 0.50), r * 0.7, r * 1.38, WHITE, rough=0.8, pattern=24)
    s.face([(r * 1.02, *q) for q in arch(r * 0.36)], (1.5, 0.75, 0.22), pattern=255)


def sledge(b, x, y, turn, color):
    s = Spot(b, x, y, float(ground(x, y)), turn)
    for v in (-2.6, 2.6):
        s.bar((-7, v, 0.6), (6, v, 0.6), 0.4, color, 6)
        s.bar((6, v, 0.6), (8.6, v, 3.8), 0.4, color, 6)
        for u in (-5, 0, 5):
            s.bar((u, v, 0.6), (u, v, 3.0), 0.35, color, 5)
    for v in (-2.6, -0.9, 0.9, 2.6):
        s.box((0, v, 3.0), (15, 1.3, 0.6), (0.50, 0.30, 0.13), bottom=True, rough=0.7)


def bunting(b, r0, a0, a1, posts):
    """Small flags in many colours on a string between poles along the shore: pointed and square ones in turn"""
    a, last, n = np.linspace(a0, a1, posts), None, 0
    for q in a:
        for r in np.arange(r0, 330, 2.0):
            x, y = polar(r, q)
            if shore(x, y) > 6:
                break
        z = float(ground(x, y))
        b.cylinder((x, y, z - 1), 0.8, 23, WOOD[2], 8, rough=0.8)
        b.ball((x, y, z + 22.5), 1.5, WHITE, 10, squash=0.7)
        p = np.array((x, y, z + 21.5))
        if last is not None:
            m = max(int(np.linalg.norm(p - last) / 7), 2)
            way = [last + (p - last) * t - (0, 0, 20 * t * (1 - t)) for t in np.linspace(0, 1, m + 1)]
            for u, w in zip(way, way[1:]):
                b.bar(u, w, 0.16, (0.10, 0.09, 0.08), 4)
                e, down, c = (w - u) * 0.72, np.array((0, 0, 5.4)), PAINT[n % 4]
                u = u + (w - u) * 0.14
                if n % 2:
                    b.add([u, u + e, u + e / 2 - down], np.tile(np.cross(e, down), (3, 1)), [(0, 1, 2)], c, rough=0.8, shade=1.0)
                else:
                    b.quad([u, u + e, u + e - down * 0.75, u - down * 0.75], c, rough=0.8, shade=1.0)
                n += 1
        last = p


def balloon(b, at, r, colors):
    """A hot air balloon in stripes"""
    at = np.array(at, float)
    a = np.linspace(-0.32 * math.pi, math.pi / 2, 14)
    line = np.column_stack([r * np.cos(a), r * 1.08 * np.sin(a)])
    line = np.vstack([(r * 0.22, -r * 1.30), line])
    n = 18
    c, first = len(colors), len(b.v)
    b.lathe(at, line, (1, 1, 1), n * 2, rough=0.6, shade=1.0)
    v = b.v.pop()                                                                                    # every stripe gets its own corners, so the colours do not run into each other
    I = b.i.pop() - (b.n - len(v))
    b.n -= len(v)
    col = I[:, 0] % (2 * n + 1)
    for k in range(c):
        use = I[(col // (2 * n // 12)) % c == k]
        w = v.copy()
        w["color"][:, :3] = np.round(np.sqrt(np.array(colors[k])) * 255)
        b.v.append(w), b.i.append(use + b.n)
        b.n += len(w)
    b.box(at - (0, 0, r * 1.95), (r * 0.36, r * 0.36, r * 0.30), (0.36, 0.20, 0.08), bottom=True)
    for u in (-1, 1):
        for w in (-1, 1):
            b.bar(at + (u * r * 0.17, w * r * 0.17, -r * 1.66), at + (u * r * 0.17, w * r * 0.17, -r * 1.28), r * 0.012, (0.08, 0.06, 0.05), 4)


def build(night=False):
    sky, low = (0.30, 0.43, 0.66), (0.34, 0.40, 0.50)
    b, far = Builder(1000, sky, low, 11), Builder(4000, sky, low, 12)
    r = b.rng
    for q, a, w, d, h, turn in HOUSES:
        chalet(b, *polar(q, a), w, d, h, a * DEG + math.pi + turn)
    chapel(b, *polar(*CHAPEL), CHAPEL[1] * DEG + math.pi - 0.1)
    lift(b)
    slalom(b)
    for q, a, h, scarf, hat in ((279, 178, 17, RED, 1), (276, 184, 12, YELLOW, 0), (283, 262, 21, GREEN, 1), (281, 104, 19, BLUE, 1), (279, 98, 13, RED, 0), (283, 44, 20, YELLOW, 0), (280, 349, 18, RED, 1), (282, 309, 16, GREEN, 0)):
        x, y = polar(q, a)
        while shore(x, y) < 7:
            q += 2
            x, y = polar(q, a)
        snowman(b, x, y, h, scarf, hat, a * DEG + math.pi + r.uniform(-0.4, 0.4))
    igloo(b, *polar(305, 88), 19, 88 * DEG + math.pi + 0.35)
    igloo(b, *polar(318, 276), 21, 276 * DEG + math.pi - 0.4)
    for q, a, c in ((286, 48, RED), (290, 108, BLUE), (284, 256, RED), (290, 347, YELLOW), (287, 206, GREEN)):
        sledge(b, *polar(q, a), r.uniform(0, 6), c)
    for a0, a1, n in ((198, 250, 6), (106, 140, 5), (4, 36, 5), (334, 352, 3)):
        bunting(b, 262, a0, a1, n)
    for q, a in ((292, 22), (292, 222), (290, 128), (296, 304)):                                       # skis that stand in the snow
        x, y = polar(q, a)
        for k in range(4):
            s = Spot(b, x, y, float(ground(x, y)) - 1, a * DEG)
            u = 4.5 * k - 7
            for o in (-0.8, 0.8):
                s.box((0.3 * o, u + o, 0), (0.5, 1.3, 17 + k % 2 * 2), PAINT[(k + int(a)) % 4], rough=0.3, coat=0.7)
    # firs: close together in woods, none where people ski, live or float past
    A, B = (np.array(q) for q in LIFT)
    d = (B - A) / np.linalg.norm(B - A)
    done = []
    for q in np.sort(285 + 690 * r.random(620) ** 0.85):
        if len(done) == 215:
            break
        a = r.uniform(0, 360)
        x, y = polar(q, a)
        h = r.uniform(27, 47) + 24 * (q - 285) / 700
        p = np.array((x, y)) - A
        if shore(x, y) < 16 or piste(x, y) > 0 or fbm(x / 150, y / 150 + 7, 2) < 0.45 or (-30 < p @ d < 700 and abs(p[0] * d[1] - p[1] * d[0]) < 34):
            continue
        if any(math.hypot(x - u, y - v) < s + 15 for (u, v), s in PADS) or any(math.hypot(x - u, y - v) < 0.40 * (h + k) for u, v, k in done):
            continue
        if any(q < pr and abs((a - pa + 180) % 360 - 180) * DEG * q < 24 for pr, pa, *_ in HOUSES + [CHAPEL]) or math.hypot(x - polar(305, 88)[0], y - polar(305, 88)[1]) < 40 or math.hypot(x - polar(318, 276)[0], y - polar(318, 276)[1]) < 42:
            continue                                                                                  # the view to the houses stays free
        done.append((x, y, h))
        fir(b, x, y, float(ground(x, y)) - 0.5, h)
    n = 0
    for q in np.sort(1000 + 1250 * far.rng.random(6000) ** 1.2):                                      # from near to far
        if n == 700:
            break
        a = far.rng.uniform(0, 360)
        x, y = polar(q, a)
        z = float(ground(x, y))
        if shore(x, y) < 25 or fbm(x / 260, y / 260 + 7, 3) < 0.46 or z > 260 or (abs(a - 325) < 5 and q < 1100):
            continue
        fir(far, x, y, z - 2, far.rng.uniform(48, 82), False)
        n += 1
    for q, a, z, size, c in ((1500, 186, 330, 62, (RED, (0.82, 0.80, 0.74))), (2100, 158, 505, 66, (YELLOW, BLUE)), (1700, 300, 390, 60, ((0.88, 0.28, 0.02), (0.82, 0.80, 0.74), (0.03, 0.30, 0.36))), (1900, 24, 440, 64, (GREEN, YELLOW)), (1600, 80, 470, 58, (BLUE, (0.82, 0.80, 0.74)))):
        balloon(far, (*polar(q, a), z), size, c)
    land(b, np.r_[np.arange(240, 300, 5.0), np.geomspace(303, 1000, 40)], 256)            # the ground comes last: what stands before it is drawn first, so the card has less to do
    land(far, np.r_[np.geomspace(988, 3650, 66)], 310)
    far.sky_ball()
    return dict(near=b.mesh(), far=far.mesh(), light=np.array(sky), pools=[])
