"""A sunny beach on a warm island: the board lies on a tongue of sand, the sea goes around it on two sides, huts, palms and green hills stand behind.

The sea rises a little towards the horizon (7 cm for every metre). Nobody sees that as a slope, but from a camera 8 cm above the ground the sea would else be a line only a few pixels high.
Directions here are degrees from the way out to the sea: 0 = straight out, 180 = the hills; plus = to the left."""
import math

import numpy as np

from build3d import Builder

OUTWARD, LEFT, RISE = np.array((0.5000, 0.8660)), np.array((-0.8660, 0.5000)), 0.07
RED, SUN, BLUE, MINT, WHITE, CORAL, NAVY = (0.70, 0.045, 0.03), (0.88, 0.50, 0.03), (0.03, 0.24, 0.62), (0.06, 0.48, 0.40), (0.80, 0.78, 0.72), (0.82, 0.21, 0.10), (0.03, 0.08, 0.22)
WOOD, OLD, STRAW, SAND = (0.34, 0.20, 0.10), (0.40, 0.33, 0.25), (0.50, 0.35, 0.15), (0.56, 0.41, 0.235)
land = dict(pattern=33, id=0, rough=0.92)
straw = dict(pattern=33, id=1, rough=0.95)
planks = dict(pattern=33, id=3, rough=0.75)


# ---- where things are
def line(q):
    """The line of the shore, the same as shoreAt in light_programs.py: how far out it is at q cm to the left, and its slope"""
    return 325 - q * q / 1500 + 13 * np.sin(q * .013 + .6) + 6 * np.sin(q * .031), -q / 750 + .169 * np.cos(q * .013 + .6) + .186 * np.cos(q * .031)


def out(x, y):
    """How far out in the sea (cm), less than 0 on the sand"""
    f, d = line(-.8660 * x + .5 * y)
    return (.5 * x + .8660 * y - f) / np.sqrt(1 + d * d)


def at(deg, r, z=0.0):
    a = math.radians(deg)
    p = r * (math.cos(a) * OUTWARD + math.sin(a) * LEFT)
    return np.array((p[0], p[1], z))


def level(x, y):
    """The height of the still water: rises from the shore, far out it is the same all around, so that the horizon is straight"""
    s, q = out(x, y), np.hypot(x, y)
    step = lambda v, a, b: np.clip((v - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((v - a) / (b - a), 0, 1))
    w = step(q, 700, 2600) * step(s, 0, 500)
    return RISE * ((1 - w) * s + w * (q * 0.98 - 330))


def sea(deg, r):
    """A place on the water, at its height"""
    p = at(deg, r)
    p[2] = max(float(level(p[0], p[1])), 0) + 2.5
    return p


def face(p):
    """The turn of a thing at p that looks to the middle"""
    return math.atan2(-p[1], -p[0])


# ---- shapes
def sheet(b, P, color, away=None, up=False, sharp=False, **k):
    """A bent surface through a grid of points P (n, m, 3). away = a point behind it (its light sides look away from there)"""
    P = np.asarray(P, float)
    n, m = P.shape[:2]
    N = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)).reshape(-1, 3)
    N /= np.linalg.norm(N, axis=1)[:, None] + 1e-9
    F = P.reshape(-1, 3)
    if away is not None:
        N *= np.where(((F - away) * N).sum(1) < 0, -1, 1)[:, None]
    if up:
        N *= np.where(N[:, 2] < 0, -1, 1)[:, None]
    g = np.arange(n * m).reshape(n, m)[:-1, :-1].ravel()
    if sharp:                                                        # every piece in one colour, so that stripes do not run into each other
        four, C = np.stack([g, g + 1, g + m + 1, g + m], 1), np.asarray(color, float).reshape(n, m, 3)[:-1, :-1].reshape(-1, 3)
        b.add(F[four].reshape(-1, 3), N[four].reshape(-1, 3), (np.arange(len(g))[:, None, None] * 4 + np.array([(0, 1, 2), (0, 2, 3)])[None]).reshape(-1, 3), np.repeat(C, 4, 0), **k)
        return
    b.add(F, N, np.concatenate([np.stack([g, g + 1, g + m + 1], 1), np.stack([g, g + m + 1, g + m], 1)]), color if np.ndim(color) < 3 else np.asarray(color).reshape(-1, 3), **k)


def egg(b, p, U, V, W, color, n=14, m=12, **k):
    """A ball pulled long along three ways; W = its long axis. color may be a function of (across, along) of a piece, both -1 to 1"""
    t, a = np.linspace(-1, 1, n), np.linspace(0, 2 * math.pi, m + 1)
    w = np.sqrt(np.maximum(1 - np.abs(t) ** 2.3, 0))[:, None, None]
    P = np.asarray(p) + w * (np.cos(a)[None, :, None] * U + np.sin(a)[None, :, None] * V) + t[:, None, None] * np.asarray(W)
    c = color(np.repeat(np.cos(a + math.pi / m)[None], n, 0), np.repeat(t[:, None] + 1 / (n - 1), m + 1, 1)) if callable(color) else color
    sheet(b, P, c, away=np.asarray(p), **k)


class Here:
    """Boxes and bars in the own directions of a thing: u = to its front, v = to its left"""
    def __init__(self, b, p, turn):
        self.b, self.p, self.turn, self.c, self.s = b, np.asarray(p, float), turn, math.cos(turn), math.sin(turn)

    def __call__(self, u, v, z):
        return np.array((self.p[0] + self.c * u - self.s * v, self.p[1] + self.s * u + self.c * v, self.p[2] + z))

    def box(self, u, v, z, size, color, turn=0.0, **k):
        self.b.box(self(u, v, z), size, color, self.turn + turn, **dict(dict(bottom=True), **k))

    def bar(self, a, e, r, color, n=6, **k):
        self.b.bar(self(*a), self(*e), r, color, n, **k)

    def quad(self, P, color, **k):
        self.b.quad([self(*q) for q in P], color, **k)


def deck(b, a, e, wide, color, thick=0.9):
    """Boards laid across the way from a to e"""
    a, e = np.asarray(a, float), np.asarray(e, float)
    d = e - a
    n = np.array((-d[1], d[0], 0)) / np.hypot(*d[:2]) * wide / 2
    long = np.linalg.norm(d)
    P = np.array([a - n, e - n, e + n, a + n])
    b.quad(P, color, pattern=33, id=2, rough=0.75)
    b.v[-1]["pos"][:, 3] = np.round(np.array((0, long, long, 0)) / 2000 * 32767)
    for f in (-1, 1):
        q = [a + f * n - (0, 0, thick), e + f * n - (0, 0, thick), e + f * n, a + f * n]
        b.quad(q if f < 0 else q[::-1], np.array(color) * 0.75, rough=0.8)
    b.quad(P[::-1] - (0, 0, thick), np.array(color) * 0.5, rough=0.9)


def roof(h, u, v, z, w, d, high, color=STRAW, ridge=0.35, over=0.0, **k):
    """A roof with four sides; ridge = how long its top is against its foot"""
    k = dict(straw, **k)
    x, y, r = w / 2, d / 2, d / 2 * ridge
    lo, top = [(u - x, v - y, z), (u + x, v - y, z), (u + x, v + y, z), (u - x, v + y, z)], [(u, v - r, z + high), (u, v + r, z + high)]
    for a, c, e, f in ((1, 2, 1, 0), (3, 0, 0, 1)):
        h.quad([lo[a], lo[c], top[e], top[f]], color, shade=1.0, **k)
    for a, c, e in ((0, 1, 0), (2, 3, 1)):
        h.quad([lo[a], lo[c], top[e], np.array(top[e]) - (0.05 if a else -0.05, 0, 0)], color, shade=1.0, **k)
    h.quad(lo[::-1], np.array(color) * 0.35, shade=0.6, rough=0.95)
    for a in range(4):                                               # its thick edge
        p, q = np.array(lo[a]), np.array(lo[(a + 1) % 4])
        h.quad([p - (0, 0, 1.5), q - (0, 0, 1.5), q, p], np.array(color) * 0.75, shade=0.9, **k)


def palm(b, p, tall, r, fine=1.0, lean=None):
    """A coconut palm with leaves made of many narrow blades"""
    p, a = np.asarray(p, float), r.uniform(0, 6.28) if lean is None else lean
    rings, sides = (9, 9) if fine > 0.5 else (5, 6)
    bow, t = tall * r.uniform(0.10, 0.34), np.linspace(0, 1, rings)
    way = p + np.stack([bow * t ** 1.8 * math.cos(a), bow * t ** 1.8 * math.sin(a), tall * (t - 0.06 * t * t)], 1)
    ang, tone = np.linspace(0, 2 * math.pi, sides), np.array((0.36, 0.27, 0.18)) * r.uniform(0.85, 1.15)
    R = tall * (0.017 + 0.011 * (1 - t) + 0.016 * np.exp(-t * 14)) + 0.25
    sheet(b, way[:, None, :] + R[:, None, None] * np.stack([np.cos(ang), np.sin(ang), 0 * ang], 1)[None], tone, pattern=33, id=4)
    v = b.v[-1]                                                       # straight out from the trunk, also where it bends
    v["normal"][:, 0], v["normal"][:, 1], v["normal"][:, 2] = np.tile(np.cos(ang) * 127, rings), np.tile(np.sin(ang) * 127, rings), 0
    top, V, N, C, leaves, blades = way[-1], [], [], [], int(15 if fine > 0.6 else 11), max(int(14 * fine), 6)
    for i in range(leaves):
        b0, up, old = a + i * 2.39996, 1.05 - 1.25 * (i / leaves) + r.uniform(-0.12, 0.12), i / leaves
        d, n, long = np.array((math.cos(b0), math.sin(b0), 0)), np.array((-math.sin(b0), math.cos(b0), 0)), tall * r.uniform(0.40, 0.50) + 5
        s = (np.arange(blades) + 0.6) / blades
        fall = r.uniform(0.62, 0.85)
        spot = lambda q: top + long * (d * (q * math.cos(up * 0.75))[:, None] + np.outer(q * math.sin(up) - fall * q * q, (0, 0, 1)))
        step = 0.5 / blades
        A, B = spot(s - step * 1.1), spot(s + step * 1.1)
        T = (B - A) / np.linalg.norm(B - A, axis=1)[:, None]
        size = long * 0.33 * np.sin(math.pi * (0.10 + 0.86 * s)) ** 0.75
        green = np.array((0.150, 0.34, 0.030)) * (1 - 0.25 * old) + np.array((0.12, 0.07, 0.0)) * old * r.uniform(0.2, 1)
        for f in (-1, 1):
            way_ = T * 0.62 + f * n * 0.85 - np.array((0, 0, 1)) * (0.18 + 0.45 * old + 0.3 * s[:, None])
            tip = (A + B) / 2 + way_ / np.linalg.norm(way_, axis=1)[:, None] * size[:, None]
            V.append(np.stack([A, B, tip], 1).reshape(-1, 3))
            N.append(np.repeat((np.array((0, 0, 0.85)) + f * n * 0.40 + d * 0.25)[None], 3 * blades, 0))
            shade = r.uniform(0.75, 1.2, blades)[:, None, None] * np.array((0.62, 0.62, 1.25))[None, :, None]
            C.append((green * shade).reshape(-1, 3))
    V, N, C = np.vstack(V), np.vstack(N), np.vstack(C)
    b.add(V, N, np.arange(len(V)), C, rough=0.8, pattern=21, shade=0.85)
    for i in range(5 if fine > 0.6 else 0):
        q = a + i * 1.256
        b.ball(top + tall * np.array((0.035 * math.cos(q), 0.035 * math.sin(q), -0.03)), tall * 0.024 + 0.2, (0.16, 0.13, 0.03) if i % 2 else (0.12, 0.20, 0.04), 8, rough=0.5)


def umbrella(b, p, r, high, wide, one, two, tilt=0.22, lean=None):
    """A sunshade; its cloth has ten pieces in two colours"""
    a = r.uniform(0, 6.28) if lean is None else lean
    d, n = np.array((math.cos(a), math.sin(a), 0)), np.array((-math.sin(a), math.cos(a), 0))
    up, side = np.array((0, 0, 1)) * math.cos(tilt) + d * math.sin(tilt), d * math.cos(tilt) - np.array((0, 0, 1)) * math.sin(tilt)
    p = np.asarray(p, float)
    top = p + (0, 0, high * 0.45) + up * high * 0.55
    b.bar(p, p + (0, 0, high * 0.47), 0.42, WHITE, 8, rough=0.4)
    b.bar(p + (0, 0, high * 0.45), top + up * 1.6, 0.38, WHITE, 8, rough=0.4)
    b.ball(top + up * 1.7, 0.7, one, 8)
    b.ball(p, 3.4, SAND, 10, squash=0.35, **land)
    k = 10
    for i in range(k):
        g = np.linspace(i, i + 1, 4) * 2 * math.pi / k
        e = np.linspace(0.02, 1, 5)
        sag = 1 - 0.05 * np.sin(np.linspace(0, math.pi, 4))
        P = top + (wide * e)[:, None, None] * sag[None, :, None] * (np.cos(g)[None, :, None] * side + np.sin(g)[None, :, None] * n) - (wide * 0.42 * e ** 1.7)[:, None, None] * up
        c = np.array(one if i % 2 else two)
        sheet(b, P, c, away=top - up * wide, rough=0.75, shade=1.0)
        sheet(b, P - up * 0.25, c * 0.62 + 0.03, away=top + up * wide * 3, rough=0.9, shade=1.0)


def towel(b, p, turn, one, two):
    h = Here(b, p, turn)
    for i in range(9):
        h.box((i - 4) * 2.6, 0, 0.05, (2.6, 10.5, 0.35), one if i % 2 == 0 else two, rough=0.95, bottom=False)
    h.box(-9.2, 0, 0.4, (3.4, 6.5, 1.5), two, rough=0.95)


def chair(b, p, turn, color):
    """A long chair of wood with cloth"""
    h = Here(b, p, turn)
    for v in (-3.6, 3.6):
        h.bar((-7, v, 0), (5, v, 4.4), 0.32, WOOD)
        h.bar((-9, v, 9.6), (3.5, v, 0), 0.32, WOOD)
    for u, z in ((-9, 9.6), (5, 4.4), (-2.5, 4.8)):
        h.bar((u, -3.8, z), (u, 3.8, z), 0.28, WOOD)
    t = np.linspace(0, 1, 7)
    cloth = [(-9 + 14 * q, 9.6 - 5.2 * q - 5.4 * math.sin(math.pi * q) * (1 - 0.25 * q)) for q in t]
    for (u, z), (u2, z2), i in zip(cloth, cloth[1:], range(6)):
        for j in range(5):
            v, v2 = -3.3 + 1.32 * j, -3.3 + 1.32 * (j + 1)
            h.quad([(u, v, z), (u2, v, z2), (u2, v2, z2), (u, v2, z)], color if j % 2 == 0 else WHITE, rough=0.85, shade=1.0)


def surfboard(b, p, turn, long, one, two, lean=0.16):
    """Stands in the sand"""
    c, s = math.cos(turn), math.sin(turn)
    V = np.array((-s, c, 0))
    W = np.array((-c * math.sin(lean), -s * math.sin(lean), math.cos(lean)))
    U = np.cross(V, W)
    paint = lambda x, t: np.where(((np.abs(x) < 0.30) & (t > -0.45) | (t < -0.60))[..., None], np.array(two), np.array(one))
    egg(b, np.asarray(p) + W * long * 0.44, V * long * 0.135, U * long * 0.022, W * long / 2, paint, 17, 16, sharp=True, rough=0.2, coat=0.9, shade=1.0)


def hut(b, p, turn, r, wall, trim, w=52, d=58, legs=17, tall=27):
    """A hut on posts with a terrace, stairs and a roof of dry leaves"""
    h, y = Here(b, p, turn), 17.0
    for u in (-w / 2 + 2, 0, w / 2 - 2, w / 2 + y - 2):
        for v in (-d / 2 + 2, 0, d / 2 - 2):
            h.bar((u, v, -2), (u, v, legs), 1.15, OLD, 8, pattern=3)
    for v in (-d / 2 + 2, d / 2 - 2):
        h.bar((-w / 2 + 2, v, 2), (0, v, legs - 1), 0.6, OLD)
        h.bar((w / 2 - 2, v, 2), (0, v, legs - 1), 0.6, OLD)
    deck(b, h(-w / 2, 0, legs + 1.4), h(w / 2 + y, 0, legs + 1.4), d + 2, (0.46, 0.33, 0.20), 1.8)
    z = legs + 1.4
    h.box(0, 0, z, (w - 6, d - 6, tall), wall, bottom=False, **planks)
    for u in (-w / 2 + 3, w / 2 - 3):
        for v in (-d / 2 + 3, d / 2 - 3):
            h.box(u, v, z, (1.8, 1.8, tall), trim)
    f = w / 2 - 3
    h.box(f, 0, z, (0.9, 13, 21), trim)                               # the door
    h.box(f + 0.25, 0, z, (1.0, 10.4, 19.4), np.array(trim) * 0.25 + np.array(WOOD) * 0.7, **planks)
    h.box(f + 0.7, 3.6, z + 9, (0.7, 0.9, 0.9), SUN, rough=0.3, metal=1.0)
    spots = [(f, v, 0.0) for v in (-d * 0.30, d * 0.30)] + [(u * (w / 2), (d / 2 - 3) * q, math.pi / 2 * q) for q in (-1, 1) for u in (-0.42, 0.42)]
    for u, v, q in spots:                                             # windows with shutters
        g = Here(b, h(u, v, 0), turn + q)
        g.box(0, 0, z + 9, (0.9, 9.4, 10.4), trim)
        g.box(0.3, 0, z + 9.9, (0.9, 7.6, 8.6), (0.035, 0.07, 0.09), rough=0.08, coat=1.0)
        g.box(0.6, 0, z + 9.9, (0.7, 0.6, 8.6), trim)
        for k in (-1, 1):
            g.box(0.5, k * 6.6, z + 9, (0.6, 3.6, 10.4), np.array(trim) * 0.9)
            for m in range(5):
                g.box(0.85, k * 6.6, z + 10 + 1.8 * m, (0.3, 2.8, 0.7), np.array(trim) * 0.7)
        g.box(1.4, 0, z + 7.2, (2.2, 9.4, 1.8), WOOD)
        for m in range(6):
            b.ball(g(1.5, -3.9 + 1.55 * m, z + 9.6), 1.05, [CORAL, SUN, WHITE][m % 3] if m % 2 else (0.08, 0.25, 0.05), 6, rough=0.9)
    e = w / 2 + y - 1.2                                               # the terrace
    for v in (-d / 2 + 1, -7, 7, d / 2 - 1):
        h.box(e, v, z, (1.4, 1.4, tall - 2 if abs(v) > 8 else 10), trim)
    for z2 in (4.5, 8.6):
        for q in (-1, 1):
            h.bar((e, q * 7, z + z2), (e, q * (d / 2 - 1), z + z2), 0.45, trim)
            h.bar((w / 2 - 3, q * (d / 2 - 1), z + z2), (e, q * (d / 2 - 1), z + z2), 0.45, trim)
    for q in (-1, 1):
        for m in range(5):
            v = q * (9.5 + m * (d / 2 - 11) / 5)
            h.bar((e, v, z), (e, v, z + 8.6), 0.28, trim)
    n = max(int(z / 2.6), 4)
    for i in range(n):                                                # stairs
        h.box(e + 1.5 + 2.5 * (n - i), 0, z * i / n, (3.2, 12.5, 1.0), (0.46, 0.33, 0.20))
    for q in (-6.4, 6.4):
        h.bar((e, q, z - 0.5), (e + 2.5 * n + 2, q, 0), 0.7, OLD)
        h.bar((e, q, z + 9), (e + 2.5 * n, q, 9), 0.4, trim)
        h.bar((e + 2.5 * n, q, 0), (e + 2.5 * n, q, 9), 0.55, trim)
    roof(h, y / 2 - 1, 0, z + tall - 3, w + y + 12, d + 14, 23)
    roof(h, y / 2 - 1, 0, z + tall + 14, (w + y) * 0.42, d * 0.62, 11, np.array(STRAW) * 1.12, 0.5)
    lamp = h(e - 3, -d * 0.3, z + tall - 7)
    b.ball(lamp, 1.6, (1.5, 1.0, 0.5), 10, pattern=255)


def flags(b, a, e, sag, r, n=13):
    """A string with small coloured flags"""
    a, e = np.asarray(a, float), np.asarray(e, float)
    t = np.linspace(0, 1, n + 1)
    w = a + np.outer(t, e - a) - np.outer(4 * sag * t * (1 - t), (0, 0, 1))
    side = np.cross(e - a, (0, 0, 1.0))
    side /= np.linalg.norm(side)
    for i in range(n):
        b.bar(w[i], w[i + 1], 0.14, WHITE, 4)
        p, q = w[i] * 0.85 + w[i + 1] * 0.15, w[i] * 0.15 + w[i + 1] * 0.85
        tip = (p + q) / 2 - (0, 0, np.linalg.norm(q - p) * 1.15) + side * r.uniform(-0.8, 0.8)
        b.add([p, q, tip], np.tile(side + (0, 0, 0.3), (3, 1)), [(0, 1, 2)], (RED, SUN, BLUE, WHITE, MINT)[i % 5], rough=0.8, shade=1.0)


def boat(b, p, turn, long, hull, sail, stripe, mast=1.25, sails=True):
    """A sailing boat; p = at the line of the water"""
    x = np.linspace(-1, 1, 13)
    half = long * 0.15 * np.where(x < 0, 1 - 0.28 * np.abs(x) ** 2, np.maximum(1 - np.abs(x) ** 2.4, 0.0) ** 0.8) + 0.01
    top, q = long * (0.085 + 0.055 * np.maximum(x, 0) ** 2 + 0.012 * x * x), np.linspace(-1, 1, 9)
    h = Here(b, p, turn)
    f = lambda u, v, z: h.p + np.stack([h.c * u - h.s * v, h.s * u + h.c * v, z + 0 * u], -1)
    X, S = np.meshgrid(x * long / 2, q, indexing="ij")
    Y, Z = half[:, None] * np.sign(S) * np.abs(S) ** 0.55, top[:, None] - (top[:, None] + long * 0.06) * (1 - np.abs(S) ** 2.6)
    band = np.where((np.abs(S) > 0.93)[..., None], np.array(stripe), np.array(hull))
    sheet(b, f(X * (1 + 0.05 * np.abs(S)), Y, Z), band, away=h(0, 0, long * 0.05), sharp=True, rough=0.25, coat=0.8, shade=1.0)
    D = np.stack([-half, half], 1)
    sheet(b, f(np.repeat(x[:, None] * long / 2, 2, 1) * 1.04, D * 0.97, np.repeat(top[:, None], 2, 1) - long * 0.012), (0.42, 0.26, 0.12), up=True, rough=0.6, shade=1.0)
    y = half[0]
    h.quad([(-long * 0.52, -y, top[0]), (-long * 0.52, y, top[0]), (-long * 0.5, y * 0.4, -long * 0.03), (-long * 0.5, -y * 0.4, -long * 0.03)][::-1], np.array(hull) * 0.9, rough=0.3)
    h.box(-long * 0.03, 0, long * 0.07, (long * 0.26, long * 0.16, long * 0.075), WHITE, taper=0.85, rough=0.3)
    for v in (-1, 1):
        h.box(-long * 0.03, v * long * 0.077, long * 0.10, (long * 0.18, long * 0.012, long * 0.025), (0.03, 0.05, 0.07), rough=0.1)
    m = long * mast
    h.bar((long * 0.10, 0, 0), (long * 0.10, 0, m), long * 0.011, (0.66, 0.64, 0.60), 8, rough=0.4)
    h.bar((long * 0.10, 0, long * 0.20), (-long * 0.44, long * 0.05, long * 0.19), long * 0.008, (0.66, 0.64, 0.60), 6)
    for u, z in ((long * 0.53, top[-1]), (-long * 0.5, top[0])):
        h.bar((u, 0, z), (long * 0.10, 0, m * 0.98), 0.0022 * long + 0.04, (0.3, 0.3, 0.3), 3)
    if not sails:
        return
    t, s = np.linspace(0, 1, 11), np.linspace(0, 1, 7)
    for foot, tack, high, clew, low, belly in (((long * 0.09), 0, m * 0.96, -long * 0.43, long * 0.21, 0.055), (long * 0.50, 0, m * 0.80, long * 0.13, long * 0.17, 0.075)):
        T, S = np.meshgrid(t, s, indexing="ij")
        luff = foot + (long * 0.10 - foot) * T
        U = luff + (clew - foot) * (1 - T) ** 0.85 * S * (1 - 0.02 * T)
        V = long * belly * (np.sin(math.pi * S ** 0.8) * (1 - T * 0.6) + S * 0.9 * (1 - T))
        c = np.where(((T * 10).astype(int) % 10 < 3)[..., None] & (foot < long * 0.2), np.array(stripe), np.array(sail))
        sheet(b, f(U, V, low + (high - low) * T), c, rough=0.8, shade=1.0, sharp=True)


def crag(b, p, size, r, color, tall=0.8, n=0, faces=17, up=None):
    """A rock with faces and edges: a ball that is cut by many planes. up = another colour where it is flat on top"""
    m = n or (18 if size > 20 else 14 if size > 9 else 10)
    lat, lon = np.linspace(-0.45, math.pi / 2, m // 2 + 1), np.linspace(0, 2 * math.pi, m + 1)
    D = np.stack([np.outer(np.cos(lat), np.cos(lon)), np.outer(np.cos(lat), np.sin(lon)), np.repeat(np.sin(lat)[:, None], m + 1, 1)], 2)
    q = r.normal(size=(faces, 3)) * (1, 1, 0.8)
    q /= np.linalg.norm(q, axis=1)[:, None]
    R = np.min(np.stack([r.uniform(0.62, 0.98) / np.maximum(D @ w, 0.25) for w in q]), 0)
    R = np.minimum(R, 1.25) * (1 + 0.035 * np.sin(D @ (9, 4, 13) + r.uniform(0, 6)))
    P = np.asarray(p) + D * R[..., None] * size * (1, 1, tall)
    c = np.broadcast_to(np.asarray(color, float), P.shape) * (0.72 + 0.34 * R[..., None])
    if up is not None:
        g = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
        g = np.abs(g[..., 2]) / (np.linalg.norm(g, axis=2) + 1e-9)
        k = np.clip((g - 0.72) / 0.12, 0, 1)[..., None] * np.clip(D[..., 2:] * 4, 0, 1)
        c = c * (1 - k) + np.array(up) * k
    sheet(b, P, c, away=np.asarray(p) - (0, 0, size * 0.2), pattern=33, id=5, rough=0.9, shade=0.92)


def rocks(b, p, size, r, n=5, tone=(0.30, 0.235, 0.17)):
    p = np.asarray(p, float)
    for i in range(n):
        s = size * (1 if i == 0 else r.uniform(0.25, 0.65))
        d = r.normal(size=2) * size * (0 if i == 0 else 0.85)
        crag(b, (p[0] + d[0], p[1] + d[1], p[2]), s, r, np.array(tone) * r.uniform(0.75, 1.15), r.uniform(0.6, 1.0))


def stack(b, p, wide, tall, r):
    """A high rock that stands alone in the sea, eaten thin by the waves at its foot, with trees on it"""
    p, a, t = np.asarray(p, float), np.linspace(0, 2 * math.pi, 41), np.linspace(0, 1, 27)
    q, d = np.arange(8) * 0.785 + r.uniform(-0.25, 0.25, 8), r.uniform(0.74, 1.0, 8)
    foot = np.min(np.stack([w / np.maximum(np.cos(a - v), 0.3) for v, w in zip(q, d)]), 0)
    shelf = np.interp(t, np.linspace(0, 1, 10), r.uniform(-0.07, 0.07, 10))
    prof = 0.86 + 0.15 * np.sin(np.clip(t * 1.25 - 0.1, 0, 1) * math.pi * 0.62) + shelf - 0.55 * np.clip((t - 0.86) / 0.14, 0, 1) ** 2 + 0.16 * np.exp(-t * 16)
    prof[-1] = 0.02
    cut = 1 + 0.07 * np.sin(np.outer(t * 5, np.ones(41)) + 3 * a) + 0.05 * np.sin(9 * a + t[:, None] * 9) + 0.03 * np.sin(t[:, None] * 60)
    X = wide * foot * prof[:, None] * cut
    P = np.stack([p[0] + X * np.cos(a) + t[:, None] * 0.10 * tall, p[1] + X * np.sin(a), p[2] - 8 + np.repeat(t[:, None], 41, 1) * tall], 2)
    P[:, -1] = P[:, 0]
    tone = np.array((0.42, 0.29, 0.175)) * (0.86 + 0.20 * np.sin(t * 34) * np.sin(t * 13 + 1) - 0.40 * np.exp(-t * 14))[:, None, None]
    top = np.clip((t - 0.88) / 0.05, 0, 1)[:, None, None]
    sheet(b, P, np.broadcast_to(tone * (1 - top) + np.array((0.10, 0.24, 0.04)) * top, P.shape), away=p + (0, 0, tall * 0.4), pattern=33, id=5, rough=0.9, shade=1.0)
    c = p + (0.10 * tall, 0, tall - 14)
    for i in range(9):
        w = i * 2.4
        b.ball(c + (math.cos(w) * wide * 0.09 * i, math.sin(w) * wide * 0.09 * i, 4 - 0.8 * i), wide * r.uniform(0.22, 0.34), np.array((0.10, 0.25, 0.04)) * r.uniform(0.7, 1.3), 10, bumps=0.28, squash=0.75, pattern=21, rough=0.9, shade=1.0)
    palm(b, c + (0, 0, 2), tall * 0.42, r, 0.7)
    palm(b, c + (wide * 0.3, -wide * 0.25, 0), tall * 0.30, r, 0.7)
    rocks(b, p + (wide * 0.9, 0, -4), wide * 0.35, r, 3)
    rocks(b, p - (wide * 0.7, wide * 0.8, 4), wide * 0.3, r, 3)


def gull(b, p, turn, size=1.0):
    """A sea bird that sits and looks around"""
    c, s = math.cos(turn), math.sin(turn)
    d, n, p = np.array((c, s, 0.0)), np.array((-s, c, 0.0)), np.asarray(p, float)
    z = np.array((0, 0, 1.0))
    m = p + z * 3.3 * size
    egg(b, m, n * 1.25 * size, (z - d * 0.2) * 1.2 * size, (d - z * 0.10) * 2.9 * size, WHITE, 9, 8, shade=1.0)
    for f in (-1, 1):
        egg(b, m + n * f * 1.0 * size + z * 0.35 * size - d * 0.7 * size, n * 0.35 * size, z * 0.85 * size, (d * 1.0 - z * 0.12) * 2.9 * size, (0.33, 0.36, 0.40), 8, 6, shade=1.0)
        b.bar(p + n * f * 0.5 * size, m + n * f * 0.4 * size - z * 0.6 * size, 0.13 * size, (0.75, 0.32, 0.04), 4)
    b.bar(m + d * 1.9 * size, m + (d * 2.7 + z * 1.9) * size, 0.62 * size, WHITE, 7)
    b.ball(m + (d * 2.8 + z * 2.3) * size, 0.95 * size, WHITE, 9, shade=1.0)
    b.lathe(m + (d * 3.6 + z * 2.1) * size, [(0.3 * size, -0.1), (0.3 * size, 0.1)], (0.8, 0.4, 0.03), 5)
    b.bar(m + (d * 3.4 + z * 2.2) * size, m + (d * 4.9 + z * 1.95) * size, 0.24 * size, (0.85, 0.42, 0.03), 5)
    for f in (-1, 1):
        b.ball(m + (d * 3.2 + z * 2.55 + n * f * 0.72) * size, 0.2 * size, (0.01, 0.01, 0.01), 6, rough=0.1)


def kite(b, p, hand, size, one, two, r):
    """A kite with a tail, on a line down to the sand"""
    p, hand = np.asarray(p, float), np.asarray(hand, float)
    v = np.array((-p[1], p[0], 0)) / np.hypot(*p[:2])
    w = np.array((0.25 * v[1], -0.25 * v[0], 0.95)) + v * 0.35
    side = np.cross(w, np.array((p[0], p[1], 0)) / np.hypot(*p[:2]))
    side /= np.linalg.norm(side)
    C = [p + w * size, p + side * size * 0.66 + w * size * 0.25, p - w * size, p - side * size * 0.66 + w * size * 0.25]
    m, face_ = p + w * size * 0.25, -p / np.linalg.norm(p)
    for i in range(4):
        b.add([C[i], C[(i + 1) % 4], m - face_ * size * 0.12], np.tile(face_ + (0, 0, 0.4), (3, 1)), [(0, 1, 2)], one if i % 2 else two, rough=0.7, shade=1.0)
    t = np.linspace(0, 1, 15)
    tail = [C[2] - np.array((0, 0, 1)) * size * 2.6 * q + v * size * (0.32 * math.sin(q * 10) + 0.8 * q) for q in t]
    for i in range(14):
        b.bar(tail[i], tail[i + 1], 0.02 * size, WHITE, 4, shade=1.0)
        if i % 2:
            for f in (-1, 1):
                b.add([tail[i], tail[i] + (v * f * 0.24 + (0, 0, 0.12)) * size, tail[i] + (v * f * 0.24 - (0, 0, 0.12)) * size], np.tile(face_ + (0, 0, 0.4), (3, 1)), [(0, 1, 2)], (one, two, SUN)[i % 3], shade=1.0)
    rope = [m + (hand - m) * q - np.array((0, 0, 1)) * 30 * 4 * q * (1 - q) for q in np.linspace(0, 1, 9)]
    for q, e in zip(rope, rope[1:]):
        b.bar(q, e, 0.16, (0.7, 0.7, 0.7), 3)


def tuft(b, p, r, high, n=16):
    """Long grass on the dunes"""
    p, a = np.asarray(p, float), r.uniform(0, 6.28, n)
    d, tall = np.stack([np.cos(a), np.sin(a), 0 * a], 1), high * r.uniform(0.6, 1.1, n)[:, None]
    q, side, up = p + d * r.uniform(0, 0.18, n)[:, None] * high, np.stack([-d[:, 1], d[:, 0], 0 * a], 1), np.array((0, 0, 1.0))
    mid, tip, w = q + d * tall * 0.16 + up * tall * 0.62, q + d * tall * r.uniform(0.35, 0.75, n)[:, None] + up * tall * 0.92, high * 0.035
    V = np.stack([q - side * w, q + side * w, mid + side * w * 0.8, mid - side * w * 0.8, tip], 1).reshape(-1, 3)
    I = (np.arange(n)[:, None, None] * 5 + np.array([(0, 1, 2), (0, 2, 3), (3, 2, 4)])[None]).reshape(-1, 3)
    c = np.array((0.20, 0.27, 0.06)) * r.uniform(0.75, 1.3, n)[:, None, None] * np.array((0.6, 0.6, 1.0, 1.0, 1.35))[None, :, None]
    b.add(V, np.repeat(d * 0.5 + up * 0.8, 5, 0), I, c.reshape(-1, 3), rough=0.8, shade=0.9)


def castle(b, p, turn):
    """A castle of sand, as high as five cars"""
    h, wet = Here(b, p, turn), np.array(SAND) * 0.82
    b.lathe(h(0, 0, 0), [(33, -0.5), (29, 1.6), (26, 0.2)], np.array(SAND) * 0.75, 40, **land)
    b.lathe(h(0, 0, 0), [(24, 0), (20, 3.6), (0.1, 4.0)], wet, 32, **land)
    def tower(u, v, z, r, high, roofed, flag=None):
        b.lathe(h(u, v, z), [(r * 1.14, 0), (r, 2), (r * 0.95, high), (r * 1.18, high + 1), (r * 1.18, high + 2)], wet * 1.05, 18, **land)
        b.lathe(h(u, v, z + high + 2), [(r * 1.18, 0), (0.05, 0.1)], wet * 1.05, 18, **land)
        for i in range(8):
            a = i * math.pi / 4
            b.box(h(u + r * math.cos(a), v + r * math.sin(a), z + high + 2), (r * 0.34, r * 0.42, 1.2), wet * 1.1, turn + a, **land)
        for i in range(3):
            a = (i - 1) * 0.9
            b.box(h(u + r * 0.93 * math.cos(a), v + r * 0.93 * math.sin(a), z + high * 0.55), (0.5, r * 0.26, 2.0), np.array(SAND) * 0.22, turn + a)
        t = z + high + 2
        if roofed:
            b.cone(h(u, v, t), r * 0.95, r * 1.9, wet * 1.12, 18, **land)
            t += r * 1.85
        if flag:
            b.bar(h(u, v, t - 0.5), h(u, v, t + 6.5), 0.16, WOOD, 5)
            b.add([h(u, v, t + 6.4), h(u, v, t + 3.2), h(u - 1, v + 5.6, t + 4.8)], np.tile((h.c, h.s, 0.3), (3, 1)), [(0, 1, 2)], flag, rough=0.8, shade=1.0)
    for u in (-13, 13):
        for v in (-13, 13):
            tower(u, v, 2.6, 4.2, 9.5, True, (RED, SUN, BLUE, MINT)[(u > 0) + 2 * (v > 0)])
    for u, v, sx, sy in ((-13, 0, 3, 20), (13, 0, 3, 20), (0, -13, 20, 3), (0, 13, 20, 3)):
        h.box(u, v, 2.6, (sx, sy, 7.4), wet, **land)
        for i in range(5):
            k = (i - 2) * 3.6
            h.box(u + (k if sx > sy else 0), v + (0 if sx > sy else k), 10, (1.7, 1.7, 1.5), wet * 1.1, **land)
    h.box(14.6, 0, 2.6, (0.6, 5, 5.4), np.array(SAND) * 0.2)
    tower(0, 0, 3.5, 7.2, 15, False)
    tower(0, 0, 18, 4.6, 8, True, RED)
    b.cylinder(h(27, 24, 0), 4.3, 8, BLUE, 20, r2=5.4, rough=0.3, coat=0.6)    # bucket and spade
    b.cylinder(h(27, 24, 7.2), 4.7, 1, SAND, 20, **land)
    h.bar((25, -24, 0.6), (32, -34, 12), 0.6, SUN, 8, rough=0.3, coat=0.6)
    h.bar((31, -36, 12.4), (33.4, -32.4, 12.2), 0.7, SUN, 8, rough=0.3, coat=0.6)


def star(b, p, turn, size, color):
    a = turn + np.arange(11) * math.pi / 5
    q = np.where(np.arange(11) % 2 == 0, size, size * 0.42)
    P = np.vstack([np.asarray(p) + (0, 0, size * 0.3), np.asarray(p) + np.stack([q * np.cos(a), q * np.sin(a), 0 * a + 0.1], 1)])
    b.add(P, np.vstack([(0, 0, 1), np.stack([np.cos(a) * 0.6, np.sin(a) * 0.6, 0 * a + 0.8], 1)]), [(0, i, i + 1) for i in range(1, 11)], color, pattern=3, shade=1.0)


def pier(b, deg, start, end, r):
    a, e = at(deg, start), at(deg, end)
    d = (e - a) / np.linalg.norm(e - a)
    n = np.array((-d[1], d[0], 0))
    high = lambda q: 13 + max(float(level(*(a + d * q)[:2])), 0) + 5 * min(q / 200, 1)
    long, step, wide, wood = end - start, 28.0, 30.0, (0.50, 0.37, 0.24)
    k = int(long / step)
    for i in range(k):
        p, q = a + d * i * step, a + d * (i + 1) * step
        p[2], q[2] = high(i * step), high((i + 1) * step)
        deck(b, p, q, wide, wood, 1.6)
        for f in (-1, 1):
            s = p + n * f * (wide / 2 - 1)
            b.bar((s[0], s[1], -4), s + (0, 0, 12.5), 1.35, np.array(OLD) * 0.85, 8, pattern=3)
            b.ball(s + (0, 0, 12.6), 1.7, WHITE, 8, squash=0.7)
            t = q + n * f * (wide / 2 - 1)
            for z, w in ((5.5, 0.4), (10.5, 0.6)):
                b.bar(s + (0, 0, z), t + (0, 0, z), w, WHITE, 6)
            if i % 4 == 2 and f > 0 or i % 4 == 0 and f < 0:
                b.bar(s, s + (0, 0, 31), 0.5, NAVY, 6, rough=0.4)
                b.bar(s + (0, 0, 31), s - n * f * 4 + (0, 0, 32), 0.4, NAVY, 6)
                b.ball(s - n * f * 4 + (0, 0, 30.6), 1.8, (1.25, 1.05, 0.72), 10, pattern=255)
        s, t = p + n * (wide / 2 - 1), p - n * (wide / 2 - 1)
        b.bar((s[0], s[1], 1), t - (0, 0, 2), 0.7, OLD, 5)
    p = a.copy()
    p[2] = high(0)
    h = Here(b, (p[0], p[1], 0), math.atan2(-d[1], -d[0]))             # stairs down to the sand
    for i in range(5):
        h.box(2 + 3 * i, 0, p[2] - 2.8 * (i + 1), (3.4, wide * 0.7, 1.1), wood)
    c = a + d * (k * step + 26)                                       # a round house at its end
    z = high(k * step)
    c[2] = 0
    b.cylinder((c[0], c[1], z - 3), 42, 3, wood, 32, pattern=3)
    for i in range(10):
        q = i * math.pi / 5 + math.atan2(d[1], d[0]) + math.pi / 10
        w = np.array((c[0] + 37 * math.cos(q), c[1] + 37 * math.sin(q), z))
        b.bar((w[0], w[1], -4), w, 1.7, np.array(OLD) * 0.85, 8, pattern=3)
        b.bar(w, w + (0, 0, 30), 1.0, WHITE, 8)
        q2 = q + math.pi / 5
        w2 = np.array((c[0] + 37 * math.cos(q2), c[1] + 37 * math.sin(q2), z))
        if i != 4:
            for y, s in ((5.5, 0.4), (10.5, 0.6)):
                b.bar(w + (0, 0, y), w2 + (0, 0, y), s, WHITE, 6)
    for i in range(20):
        g = np.linspace(i, i + 1, 3) * 2 * math.pi / 20
        e_ = np.linspace(0.01, 1, 6)
        P = np.stack([c[0] + np.outer(46 * e_, np.cos(g)), c[1] + np.outer(46 * e_, np.sin(g)), z + 53 - 24 * np.repeat(e_[:, None] ** 0.8, 3, 1)], 2)
        col = np.array(RED if i % 2 else WHITE)
        sheet(b, P, col, away=np.array((c[0], c[1], z)), rough=0.7, shade=1.0)
        sheet(b, P - (0, 0, 0.4), col * 0.5, away=np.array((c[0], c[1], z + 300)), rough=0.9, shade=0.8)
    b.bar((c[0], c[1], z + 52), (c[0], c[1], z + 68), 0.6, WHITE, 6)
    b.add([(c[0], c[1], z + 67), (c[0], c[1], z + 59), (c[0] + 17, c[1] - 9, z + 63)], np.tile((0.4, 0.8, 0.3), (3, 1)), [(0, 1, 2)], SUN, shade=1.0)


def lighthouse(b, p, r, tall=215):
    p = np.asarray(p, float)
    crag(b, p - (0, 0, 14), 60, r, (0.33, 0.265, 0.20), 0.62, 30)
    for i in range(14):
        a = i * 2.39996
        q = p + np.array((math.cos(a), math.sin(a), 0)) * r.uniform(54, 92) - (0, 0, 5)
        rocks(b, q, r.uniform(15, 30), r, 1)
    b.cylinder(p + (0, 0, 8), 45, 12, (0.44, 0.40, 0.34), 28, pattern=3)
    z0, k = p[2] + 20, 7
    rad = lambda t: 23 - 9.5 * t ** 0.8
    for i in range(k):
        t = np.linspace(i / k, (i + 1) / k, 3)
        b.lathe((p[0], p[1], z0), [(rad(q), q * tall) for q in t], RED if i % 2 else (0.84, 0.82, 0.77), 32, rough=0.45, coat=0.3, shade=1.0)
    turn = face(p)
    for t, a in ((0.02, 0.0), (0.30, 0.25), (0.52, -0.25), (0.74, 0.2)):
        g = Here(b, (p[0], p[1], z0 + t * tall), turn + a)
        g.box(rad(t) - 0.6, 0, 0, (2, 9 if t < 0.1 else 6, 17 if t < 0.1 else 10), (0.86, 0.84, 0.80))
        g.box(rad(t) - 0.1, 0, 1, (2, 7 if t < 0.1 else 4, 14 if t < 0.1 else 8), NAVY if t < 0.1 else (0.03, 0.05, 0.07), rough=0.15)
    z = z0 + tall
    b.lathe((p[0], p[1], z), [(13, -6), (21, 0), (21, 2.6), (0.1, 2.7)], (0.84, 0.82, 0.77), 28, shade=1.0)
    for i in range(16):
        a, a2 = i * math.pi / 8, (i + 1) * math.pi / 8
        w, w2 = (np.array((p[0] + 20 * math.cos(q), p[1] + 20 * math.sin(q), z + 2.6)) for q in (a, a2))
        b.bar(w, w + (0, 0, 9), 0.4, NAVY, 5)
        b.bar(w + (0, 0, 9), w2 + (0, 0, 9), 0.5, NAVY, 5)
    b.cylinder((p[0], p[1], z + 2.6), 10.5, 4, (0.84, 0.82, 0.77), 20, shade=1.0)
    b.cylinder((p[0], p[1], z + 6), 6.5, 15, (2.6, 2.1, 1.1), 16, pattern=255)
    for i in range(10):
        a = i * math.pi / 5
        w = np.array((p[0] + 10 * math.cos(a), p[1] + 10 * math.sin(a), z + 6))
        b.bar(w, w + (0, 0, 16), 0.6, NAVY, 5)
    b.lathe((p[0], p[1], z + 22), [(13.5, 0), (12.5, 2), (9, 8), (4, 12), (0.1, 13)], RED, 24, rough=0.35, coat=0.6, shade=1.0)
    b.ball((p[0], p[1], z + 36), 2.4, (0.75, 0.55, 0.2), 10, rough=0.3, metal=1.0)
    b.bar((p[0], p[1], z + 36), (p[0], p[1], z + 50), 0.5, NAVY, 5)
    g = Here(b, p + (0, 0, 14), turn)                                  # the house of its keeper
    g.box(24, -34, 0, (30, 40, 24), (0.84, 0.82, 0.77), **planks)
    roof(g, 24, -34, 24, 37, 48, 17, RED, 0.6, pattern=33, id=3)
    for v in (-46, -34, -22):
        g.box(39, v, 7, (1, 6, 9), (0.03, 0.06, 0.08), rough=0.1)


def island(far, p, r, wide, high, peaks=3, squash=0.62, pattern=33):
    """Far away in the sea: sand, then trees, then rock"""
    a, q = np.linspace(0, 2 * math.pi, 53), np.linspace(0, 1, 16)
    A, Q = np.meshgrid(a, q)
    turn = math.atan2(p[1], p[0]) + math.pi / 2
    rim = 1 + 0.10 * np.sin(3 * A + r.uniform(0, 6)) + 0.07 * np.sin(5 * A + r.uniform(0, 6)) + 0.04 * np.sin(9 * A + r.uniform(0, 6))
    X, Y = wide * Q * rim * np.cos(A), wide * squash * Q * rim * np.sin(A)
    Z = 0.10 * np.clip(1 - Q, 0, 1) ** 0.6
    for i in range(peaks):
        x, s = (i - (peaks - 1) / 2) * 0.75 / peaks + r.uniform(-0.08, 0.08), r.uniform(0.20, 0.32)
        Z = Z + r.uniform(0.55, 1.0) * np.exp(-((X / wide - x) ** 2 + (Y / wide - r.uniform(-0.1, 0.1)) ** 2) / s ** 2 * 1.6)
    rough = np.sin(X / wide * 21 + 2 * np.sin(Y / wide * 17)) * np.sin(Y / wide * 25 + 1.5) + 0.6 * np.sin(X / wide * 47 + Y / wide * 39)
    Z = high * Z * (1 - Q ** 5) * (1 + 0.10 * rough) - 14 * Q ** 8
    sand = np.clip((Q - 0.86 + 0.03 * np.sin(A * 7)) / 0.05, 0, 1)[..., None]
    rock = np.clip((Z / high - 0.80) / 0.12 + 0.25 * rough, 0, 1)[..., None]
    c = (np.array((0.075, 0.22, 0.045)) * (0.85 + 0.25 * rough[..., None])) * (1 - rock) + np.array((0.24, 0.20, 0.15)) * rock
    c = c * (1 - sand) + np.array((0.72, 0.58, 0.38)) * sand
    s, k = math.sin(turn), math.cos(turn)
    P = np.stack([p[0] + k * X - s * Y, p[1] + s * X + k * Y, p[2] + Z], 2)
    sheet(far, P, np.clip(c, 0.01, 1), up=True, shade=1.0, **land)
    return P


def hills(far, r):
    """The green land behind the beach; it goes down under the sand where the shore is"""
    deg, q = np.linspace(58, 302, 160), np.concatenate([np.linspace(430, 900, 20), np.linspace(960, 3650, 24)])
    D, R = np.meshgrid(np.radians(deg), q, indexing="ij")
    x, y = R * (np.cos(D) * OUTWARD[0] + np.sin(D) * LEFT[0]), R * (np.cos(D) * OUTWARD[1] + np.sin(D) * LEFT[1])
    inland = np.clip((-out(x, y) - 90) / 330, 0, 1)
    inland = inland * inland * (3 - 2 * inland)
    soft = lambda v, a, b: np.clip((v - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((v - a) / (b - a), 0, 1))
    dune = 17 * np.sin(x * .013 + 1.5 * np.sin(y * .009)) + 13 * np.sin(y * .019 + x * .006 + 1) + 26
    z = dune * soft(R, 470, 640) + soft(R, 640, 1500) * (95 + 55 * np.sin(x * .0048 + 1) * np.sin(y * .0041 + 2) + 16 * np.sin(x * .017 + y * .011))
    z += soft(R, 1300, 3000) * (330 + 260 * np.sin(D * 7.0 + 0.8) * np.sin(D * 3.1 + 1) + 90 * np.sin(D * 17 + R * .002) + 45 * np.sin(D * 41 + R * .004))
    z = z * inland - 6 * (1 - inland)
    green = np.clip(soft(R, 560, 800) * inland * 1.4 + 0.35 * np.sin(x * .021 + 2 * np.sin(y * .017)) * soft(R, 500, 620) - 0.1, 0, 1)[..., None]
    tall = np.clip((z - 480) / 160, 0, 1)[..., None]
    c = np.array((0.58, 0.43, 0.25)) * (1 - green) + green * (np.array((0.105, 0.26, 0.045)) * (1 - tall) + np.array((0.19, 0.20, 0.11)) * tall)
    sheet(far, np.stack([x, y, z], 2), c, up=True, shade=1.0, **land)
    from_ = np.stack([x, y, z], 2)
    return from_, inland, green[..., 0]


def water(far):
    t = np.sinh(np.linspace(-1, 1, 170) * 4.2) / math.sinh(4.2) * 2250
    s = np.concatenate([np.arange(-30, 200, 7.0), np.geomspace(207, 4300, 40)])
    f, d = line(t)
    n = np.stack([np.ones_like(d), -d], 1) / np.sqrt(1 + d * d)[:, None]
    # far out the sea opens like a fan, so that it closes the whole horizon
    P = np.stack([f, t], 1)[:, None, :] + s[None, :, None] * n[:, None, :]
    xy = P[..., :1] * OUTWARD + P[..., 1:] * LEFT
    k = np.linalg.norm(xy, axis=2, keepdims=True)
    xy = xy * np.minimum(1, 3730 / np.maximum(k, 1))
    z = level(xy[..., 0], xy[..., 1]) - 0.35
    V = np.concatenate([xy, z[..., None]], 2)
    a, m = V.shape[:2]
    g = np.arange(a * m).reshape(a, m)[:-1, :-1].ravel()
    N = np.repeat(np.concatenate([n[:, :1] * OUTWARD + n[:, 1:] * LEFT, np.full((a, 1), 0.02)], 1)[:, None], m, 1)
    far.add(V.reshape(-1, 3), N.reshape(-1, 3), np.concatenate([np.stack([g, g + 1, g + m + 1], 1), np.stack([g, g + m + 1, g + m], 1)]), (0.02, 0.4, 0.4), pattern=32, rough=0.1, shade=1.0)
    v = far.v[-1]
    v["pos"][:, 3] = np.round(np.clip(np.tile(s, a) / 4000, -1, 1) * 32767)
    v["light"][:, :3] = far.sky


def balloon(b, p, size, one, two):
    k, t = 16, np.linspace(-1.45, math.pi / 2, 14)
    for i in range(k):
        g = np.linspace(i, i + 1, 3) * 2 * math.pi / k
        rr, z = size * np.cos(t) * np.where(t < 0, 1 - 0.18 * (t / 1.45) ** 2, 1), size * np.sin(t) * np.where(t < 0, 1.25, 1)
        P = np.stack([p[0] + np.outer(rr, np.cos(g)), p[1] + np.outer(rr, np.sin(g)), p[2] + np.repeat(z[:, None], 3, 1)], 2)
        band = np.where((np.abs(t + 0.1) < 0.24)[:, None, None], np.array(WHITE), np.array(one if i % 2 else two))
        sheet(b, P, np.repeat(band, 3, 1), away=np.asarray(p), sharp=True, rough=0.6, shade=1.0)
    z = p[2] - size * 1.75
    b.box((p[0], p[1], z), (size * 0.26, size * 0.26, size * 0.2), WOOD, 0.3, bottom=True, pattern=3)
    for q in range(4):
        a = q * math.pi / 2 + 0.3 + math.pi / 4
        c = np.array((math.cos(a), math.sin(a), 0)) * size * 0.17
        b.bar((p[0] + c[0], p[1] + c[1], z), (p[0] + c[0], p[1] + c[1], p[2] - size * 1.2), size * 0.008, (0.2, 0.2, 0.2), 4)


def bar_hut(b, p, turn, r):
    """An open bar under a roof of dry leaves"""
    h = Here(b, p, turn)
    deck(b, h(-26, 0, 2.2), h(24, 0, 2.2), 78, (0.46, 0.33, 0.20), 2.4)
    for u in (-20, 18):
        for v in (-34, 34):
            h.bar((u, v, 0), (u, v, 34), 1.5, WOOD, 8, pattern=3)
    h.box(-21, 0, 2.2, (2, 66, 26), MINT, **planks)
    for z in (13, 20):
        h.box(-18.5, 0, z, (4, 58, 0.9), WOOD)
        for i in range(19):
            v = -26 + i * 2.9
            b.cylinder(h(-18.5, v, z + 0.9), 0.75, 2.6, [(0.10, 0.34, 0.08), (0.55, 0.22, 0.03), (0.5, 0.05, 0.04), (0.06, 0.24, 0.42)][int(r.integers(4))], 7, rough=0.1, coat=1.0)
            b.cylinder(h(-18.5, v, z + 3.5), 0.3, 1.2, WHITE, 6)
    h.box(6, 0, 2.2, (7, 62, 11), CORAL, **planks)
    for i in range(12):
        h.box(9.7, -28.4 + i * 5.16, 2.4, (0.4, 2.4, 10.6), WHITE)
    h.box(7, 0, 13.2, (11, 66, 1.3), (0.52, 0.32, 0.15), pattern=3, rough=0.3, coat=0.5)
    for i in range(5):
        v = -24 + 12 * i
        b.cylinder(h(17, v, 2.2), 0.5, 7, NAVY, 6)
        b.cylinder(h(17, v, 9), 2.9, 1.1, (SUN, RED, BLUE, SUN, RED)[i], 14, rough=0.4)
    for v, c in ((-20, (0.70, 0.30, 0.03)), (-15, (0.45, 0.50, 0.05)), (17, (0.62, 0.05, 0.03))):
        b.cylinder(h(7, v, 14.5), 1.0, 3.2, c, 10, r2=1.4, rough=0.08, coat=1.0)
    for i in range(6):
        b.ball(h(5, 2 + 2.2 * (i % 3), 15.8 + 1.7 * (i // 3)), 1.35, (0.80, 0.36, 0.03) if i % 2 else (0.62, 0.55, 0.05), 9)
    roof(h, -1, 0, 33, 62, 92, 22)
    roof(h, -1, 0, 49, 30, 54, 11, np.array(STRAW) * 1.12, 0.5)
    for i in range(9):
        b.ball(h(27, -40 + 10 * i, 30.2), 1.25, (1.6, 1.05, 0.5) if i % 2 else (1.3, 0.55, 0.3), 8, pattern=255)
    for v, c, e in ((-44, SUN, BLUE), (44, WHITE, CORAL)):
        surfboard(b, h(20, v, 0), turn, 44, c, e, 0.12)


def guard(b, p, turn, r):
    """The tower of the life guard"""
    h, z = Here(b, p, turn), 27.0
    for u in (-13, 13):
        for v in (-13, 13):
            h.bar((u * 1.25, v * 1.25, -1), (u, v, z), 1.3, WHITE, 8)
    for q in (-1, 1):
        h.bar((-15, q * 15, 5), (13, q * 13, z - 2), 0.6, WHITE)
        h.bar((q * 15, -15, 5), (q * 13, 13, z - 2), 0.6, WHITE)
    deck(b, h(-17, 0, z), h(21, 0, z), 34, (0.50, 0.37, 0.24), 1.6)
    h.box(-3, 0, z, (25, 26, 23), SUN, **planks)
    h.box(9.6, 0, z + 9, (0.7, 19, 10), (0.03, 0.07, 0.10), rough=0.07, coat=1.0)
    for v in (-9.8, 0, 9.8):
        h.box(9.9, v, z + 8.4, (0.8, 1.0, 11.2), WHITE)
    for v in (-13.2, 13.2):
        h.box(-3, v, z + 9, (13, 0.7, 9), (0.03, 0.07, 0.10), rough=0.07, coat=1.0)
    h.box(-1, 0, z + 23, (36, 34, 1.6), RED, rough=0.5)
    h.box(-1, 0, z + 24.6, (30, 28, 1.4), WHITE, rough=0.5)
    for v in (-16, 16):
        h.bar((20, v, z), (20, v, z + 9), 0.5, WHITE)
        h.bar((20, v, z + 9), (-16, v, z + 9), 0.5, WHITE)
    h.bar((20, -16, z + 9), (20, 16, z + 9), 0.5, WHITE)
    for q in (-4, 4):
        h.bar((20, q, z), (31, q, 0), 0.6, WHITE)
    for i in range(1, 8):
        t = i / 8
        h.bar((20 + 11 * t, -4, z * (1 - t)), (20 + 11 * t, 4, z * (1 - t)), 0.45, WHITE)
    a = np.linspace(0, 2 * math.pi, 21)                               # a life ring
    for i in range(20):
        h.bar((21, -11 + 4 * math.cos(a[i]), z + 5 + 4 * math.sin(a[i])), (21, -11 + 4 * math.cos(a[i + 1]), z + 5 + 4 * math.sin(a[i + 1])), 1.15, WHITE if i // 3 % 2 else RED, 8, rough=0.4)
    h.bar((-14, 12, z + 24), (-14, 12, z + 52), 0.5, WHITE)
    t = np.linspace(0, 1, 8)
    P = np.array([[h(-14 + 1.5 * math.sin(q * 7) * q, 12 + 18 * q, z + 50 - 10 * j - 2 * q) for j in (0, 0.5, 1)] for q in t])
    sheet(b, P, np.array([[RED, SUN, SUN]] * 8), sharp=True, rough=0.8, shade=1.0)


def net(b, p, turn):
    h = Here(b, p, turn)
    for v in (-34, 34):
        h.bar((0, v, 0), (0, v, 30), 0.9, SUN, 8)
        h.bar((0, v, 29), (0, v * 1.45, 0), 0.12, WHITE, 3)
    for z in (17, 28):
        h.box(0, 0, z, (0.4, 68, 1.3), WHITE)
    for i in range(1, 24):
        h.bar((0, -34 + i * 68 / 24, 17), (0, -34 + i * 68 / 24, 28.5), 0.13, (0.10, 0.10, 0.12), 3)
    for z in (19.2, 21.4, 23.6, 25.8):
        h.bar((0, -34, z), (0, 34, z), 0.13, (0.10, 0.10, 0.12), 3)
    ball(b, h(16, 8, 4.2), 4.2)


def ball(b, p, size, colors=(RED, WHITE, SUN, WHITE, BLUE, WHITE)):
    """A big ball for the beach"""
    t = np.linspace(-math.pi / 2, math.pi / 2, 11)
    x, z = np.array((0.8, 0.0, 0.6)), np.array((-0.6, 0.0, 0.8))
    for i, c in enumerate(colors):
        g = np.linspace(i, i + 1, 5) * 2 * math.pi / len(colors)
        N = np.cos(t)[:, None, None] * (np.cos(g)[None, :, None] * x + np.sin(g)[None, :, None] * np.array((0, 1.0, 0))) + np.sin(t)[:, None, None] * z
        sheet(b, np.asarray(p) + size * N, c, away=np.asarray(p), rough=0.25, coat=0.8, shade=0.9)


def build(night=False):
    sky, ground = (0.36, 0.50, 0.66), (0.34, 0.27, 0.17)
    b, far = Builder(1000, sky, ground, 11), Builder(4000, sky, ground, 12)
    r = b.rng
    water(far)
    land_, inland, green = hills(far, r)
    # ---- out in the sea
    pier(b, -36, 330, 760, r)
    lighthouse(b, sea(35, 800) - (0, 0, 4), r)
    for deg, q, turn, long, hull, sail, stripe in ((4, 640, 2.4, 74, WHITE, (0.84, 0.82, 0.76), CORAL), (-14, 900, 0.3, 82, NAVY, (0.84, 0.82, 0.76), SUN), (17, 890, 3.4, 66, RED, WHITE, RED), (66, 760, 1.2, 62, WHITE, (0.86, 0.60, 0.10), BLUE), (-66, 800, 5.0, 72, MINT, WHITE, MINT), (-60, 560, 1.8, 40, SUN, WHITE, NAVY)):
        boat(b, sea(deg, q), turn, long, hull, sail, stripe)
    for deg, q, turn, stripe in ((-3, 1500, 0.8, RED), (10, 2100, 2.6, BLUE), (-24, 1750, 3.6, SUN), (52, 1500, 0.4, MINT), (-80, 1500, 2.0, CORAL), (28, 1700, 1.0, NAVY)):
        boat(far, sea(deg, q), turn, 150, WHITE, (0.84, 0.82, 0.76), stripe)
    for deg, q, wide, high, peaks in ((-7, 3000, 520, 330, 3), (-50, 2600, 620, 520, 2), (19, 3200, 420, 210, 3), (56, 2500, 560, 430, 3), (80, 3000, 640, 560, 2), (-88, 2900, 520, 360, 4), (38, 3300, 380, 300, 1)):
        p = sea(deg, q) - (0, 0, 6)
        P = island(far, p, far.rng, wide, high, peaks)
        for _ in range(9):                                             # palms on its beach
            i, j = int(far.rng.integers(11, 14)), int(far.rng.integers(0, 52))
            if np.dot(P[i, j, :2] - p[:2], p[:2]) < 0:
                palm(far, P[i, j] - (0, 0, 3), far.rng.uniform(60, 100), far.rng, 0.4)
    for deg, q, size in ((-94, 640, 40), (-101, 590, 24), (-88, 700, 26), (92, 640, 30), (86, 700, 44), (97, 560, 16), (52, 470, 13), (49, 500, 9), (-56, 440, 10)):      # rocks at both ends of the bay
        rocks(b, sea(deg, q) - (0, 0, 3), size, r, 6)
    for deg, q, wide, tall in ((-80, 830, 44, 165), (75, 850, 48, 190), (-88, 930, 28, 95), (81, 940, 27, 110)):
        stack(b, sea(deg, q), wide, tall, r)
    kite(b, at(-46, 520, 175), Here(b, at(-24, 296), face(at(-24, 296)))(-14, 12, 60), 19, RED, SUN, r)
    kite(b, at(64, 560, 205), at(66, 300, 2), 22, BLUE, WHITE, r)
    kite(b, at(108, 540, 190), at(113, 372, 2), 20, MINT, CORAL, r)
    balloon(far, at(13, 1750, 620), 105, RED, SUN)
    balloon(far, at(-72, 2300, 800), 115, BLUE, MINT)
    balloon(far, at(150, 2100, 900), 110, CORAL, NAVY)
    # ---- the beach: things for a day in the sun, always out of the middle
    pairs = [(RED, WHITE), (BLUE, WHITE), (SUN, WHITE), (MINT, WHITE), (CORAL, SUN), (NAVY, WHITE)]
    for i, (deg, q) in enumerate(((58, 300), (72, 345), (47, 318), (88, 300), (100, 372), (-52, 322), (-66, 290), (-80, 340), (-94, 300), (-72, 392), (10, 285), (-12, 284), (84, 410), (-104, 372))):
        p, (one, two) = at(deg, q), pairs[i % 6]
        umbrella(b, p, r, r.uniform(27, 35), r.uniform(15, 19), one, two, 0.20, face(p) + r.uniform(-1.2, 1.2))
        turn = face(p) + r.uniform(-0.5, 0.5)
        h = Here(b, p, turn)
        if i % 3 != 1:
            towel(b, h(3, 13, 0), turn + r.uniform(-0.3, 0.3), two, pairs[(i + 2) % 6][0])
        if i % 2 == 0:
            chair(b, h(2, -13, 0), turn + 0.2, one)
        if i % 4 == 1:
            h.box(10, 10, 0, (7, 10, 6), BLUE if one != BLUE else RED, rough=0.35)
            h.box(10, 10, 6, (7.6, 10.6, 1.4), WHITE, rough=0.35)
        if i % 4 == 2:
            ball(b, h(13, -14, 4), 4)
    castle(b, at(24, 283), face(at(24, 283)) + 0.3)
    guard(b, at(-24, 296), face(at(-24, 296)), r)
    ball(b, at(37, 262, 6), 6)
    for deg, q, z in ((41, 268, 0), (43.5, 274, 0), (-9, 262, 0), (-41, 281, 0), (62, 268, 0), (-99, 280, 0), (-33.2, 352, 27.6), (-38.2, 380, 28.0)):
        gull(b, at(deg, q, z), r.uniform(0, 6.28), 1.25)
    # ---- huts, the bar and the wood behind
    for deg, q, wall, trim in ((128, 385, (0.05, 0.46, 0.46), WHITE), (152, 400, (0.84, 0.50, 0.08), WHITE), (203, 398, (0.80, 0.22, 0.11), WHITE), (228, 392, (0.08, 0.27, 0.58), (0.84, 0.70, 0.40)), (140, 545, (0.72, 0.70, 0.62), RED), (166, 560, (0.10, 0.46, 0.30), WHITE), (192, 552, (0.84, 0.50, 0.08), NAVY), (216, 560, (0.05, 0.46, 0.46), WHITE)):
        p = at(deg, q)
        hut(b, p, face(p) + r.uniform(-0.18, 0.18), r, wall, trim, w=r.uniform(48, 56), d=r.uniform(56, 66), legs=r.uniform(14, 20) + (14 if q > 500 else 0))
    p = at(177, 372)
    bar_hut(b, p, face(p), r)
    net(b, at(113, 340), face(at(113, 340)) + 0.5)
    for i, (deg, q) in enumerate(((190, 300), (191.5, 303), (193, 300), (195, 304), (140, 292), (142, 295), (246, 312), (248, 309), (250, 313))):
        one, two = ((SUN, RED), (MINT, WHITE), (WHITE, BLUE), (CORAL, SUN), (BLUE, WHITE), (WHITE, RED), (SUN, NAVY), (WHITE, MINT), (RED, WHITE))[i]
        surfboard(b, at(deg, q), face(at(deg, q)) + r.uniform(-0.25, 0.25), r.uniform(36, 46), one, two)
    a, e = at(189, 306, 17), at(196.5, 306, 17)
    for q in (a, e):
        b.bar(q * (1, 1, 0), q + (0, 0, 3), 1.0, WOOD, 6, pattern=3)
    b.bar(a, e, 0.8, WOOD, 6, pattern=3)
    boat(b, at(-116, 330, 1.5), 1.1, 62, BLUE, WHITE, SUN, 1.1, False)      # a boat on the sand
    boat(b, at(118, 285, 1.0), 2.6, 46, CORAL, WHITE, WHITE, 1.1, False)
    poles = [at(d_, q_, z_) for d_, q_, z_ in ((160, 296, 44), (169, 318, 46), (186, 318, 46), (199, 296, 44))]
    for q in poles:
        b.bar(q * (1, 1, 0), q + (0, 0, 2), 0.8, WHITE, 8)
        b.ball(q + (0, 0, 2.5), 1.4, SUN, 8)
    for q, w in zip(poles, poles[1:]):
        flags(b, q, w, 8, r, 16)
    for i in range(18):                                               # a way of boards from the bar to the board
        deck(b, at(177, 268 + i * 3.6, 0.5), at(177, 270.9 + i * 3.6, 0.5), 22, np.array((0.50, 0.37, 0.24)) * r.uniform(0.8, 1.15), 0.5)
    near = [(122, 300, 72), (136, 330, 96), (147, 330, 84), (163, 338, 104), (189, 345, 100), (212, 330, 92), (217, 345, 76), (237, 318, 98), (241, 330, 70), (110, 420, 105), (98, 455, 96), (252, 372, 110), (258, 420, 92), (69, 400, 84), (66, 420, 100), (-60, 380, 88), (-84, 420, 104), (-88, 440, 84), (43, 352, 78), (-46, 372, 92)]
    for deg, q, tall in near:
        p = at(deg, q)
        s = out(p[0], p[1])
        assert s < -8 or print("palm in the water", deg, q, s) is None
        palm(b, p - (0, 0, 1), tall, r, 1.0, lean=math.atan2(*OUTWARD[::-1]) + r.uniform(-1.4, 1.4) if abs(deg) < 100 else None)
        b.ball(p, tall * 0.075, SAND, 12, squash=0.3, **land)
        for _ in range(2):
            tuft(b, p + (r.normal() * 7, r.normal() * 7, 0), r, r.uniform(7, 13))
    # the wood on the hills
    spots = [(i, j) for i in range(4, land_.shape[0] - 4) for j in range(3, land_.shape[1]) if inland[i, j] > 0.35]
    pick = lambda lo, hi: [q for q in spots if lo < np.hypot(*land_[q][:2]) < hi]
    for lo, hi, n, tall, fine, where in ((500, 900, 46, (75, 140), 0.55, b), (940, 1500, 60, (110, 190), 0.45, far)):
        q = pick(lo, hi)
        for k in r.choice(len(q), n, replace=False):
            p = land_[q[k]] + (r.uniform(-9, 9), r.uniform(-9, 9), -3)
            if min(np.hypot(*(p[:2] - at(d_, 550)[:2])) for d_ in (140, 166, 192, 216)) > 62:
                palm(where, p, r.uniform(*tall), r, fine)
    q = pick(580, 940)
    for k in r.choice(len(q), 72, replace=False):                       # bushes
        p, s = land_[q[k]], r.uniform(9, 24)
        if max(abs(p[0]), abs(p[1])) < 960 and min(np.hypot(*(p[:2] - at(d_, 550)[:2])) for d_ in (140, 166, 192, 216)) > 70:
            for m in range(3):
                b.ball(p + (r.normal() * s, r.normal() * s, s * 0.3), s * r.uniform(0.6, 1), np.array((0.10, 0.25, 0.04)) * r.uniform(0.7, 1.3), 8, bumps=0.25, squash=0.75, pattern=21, rough=0.9)
    q = pick(960, 2300)
    for k in r.choice(len(q), 240, replace=False):
        p, s = land_[q[k]], r.uniform(32, 74)
        far.ball(p + (0, 0, s * 0.3), s, np.array((0.085, 0.22, 0.04)) * r.uniform(0.65, 1.35), 8, bumps=0.28, squash=0.8, pattern=21, rough=0.9, shade=1.0)
    for _ in range(130):                                              # grass on the sand
        deg, q = r.uniform(105, 255), r.uniform(300, 540)
        tuft(b, at(deg, q), r, r.uniform(6, 14), 14)
    for _ in range(60):                                               # small things that the sea has brought
        p = at(r.uniform(-110, 110), r.uniform(245, 330))
        if out(p[0], p[1]) < -12:
            k = r.random()
            if k < 0.3:
                star(b, p, r.uniform(0, 6), r.uniform(2, 3.4), CORAL if r.random() < 0.6 else SUN)
            elif k < 0.7:
                b.ball(p, r.uniform(0.7, 2.2), np.array((0.42, 0.37, 0.31)) * r.uniform(0.7, 1.4), 9, bumps=0.2, squash=0.6, rough=0.6)
            else:                                                     # a shell
                a, w = r.uniform(0, 6.28), np.linspace(-1.1, 1.1, 8)
                ray = np.stack([np.cos(a + w), np.sin(a + w), 0 * w], 1)
                P = np.stack([p + ray * q + (0, 0, z_) for q, z_ in ((0.1, 0.3), (1.0, 1.1), (1.9, 0.9), (2.5 + 0.0, 0.05))])
                sheet(b, P, np.where((np.arange(8) % 2 == 0)[None, :, None], (0.78, 0.60, 0.50), (0.62, 0.36, 0.27)) + 0 * P, up=True, sharp=True, rough=0.4)
    for i in range(5):                                                # wood from the sea
        p, a = at((-100, 40, 106, -40, 236)[i], 268), r.uniform(0, 3.1)
        d = np.array((math.cos(a), math.sin(a), 0.06))
        b.bar(p - d * 13 + (0, 0, 1.2), p + d * 13 + (0, 0, 1.2), 1.3, (0.55, 0.47, 0.37), 8, pattern=3)
        b.bar(p + (0, 0, 1.2), p + (d[1] * 8, -d[0] * 8, 6), 0.8, (0.55, 0.47, 0.37), 6, pattern=3)
    far.sky_ball()
    return dict(near=b.mesh(), far=far.mesh(), light=np.array(sky), pools=[])
