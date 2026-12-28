"""PALM CITY: a rich, sunny city by a warm sea at golden hour. The board lies on a square of pale stone between four worlds.

West (-x) the boulevard with a row of pastel hotels, white towers behind; east (+x) the beach with the huts of the life guards, the sea, yachts, a cruise ship;
north (+y) the marina, a white bridge and the skyline on the other side of the bay; south (-y) the lively street: motel, diner, cars to hire, a painted wall, villas.
The water rises a little on its way out (nobody sees that as a slope; from a camera 8 cm above the ground it would else be only a line)."""
import math

import numpy as np

import place_beach as B
import place_city as C
from build3d import Builder

SKY, GROUND = (0.40, 0.50, 0.62), (0.40, 0.29, 0.18)
CORAL, MINT, CREAM, YELLOW, AQUA, WHITE, PEACH, BLUE = (0.72, 0.20, 0.12), (0.24, 0.56, 0.40), (0.72, 0.58, 0.38), (0.78, 0.48, 0.09), (0.09, 0.44, 0.50), (0.74, 0.71, 0.64), (0.78, 0.37, 0.18), (0.16, 0.36, 0.60)
RED, TEAL, NAVY, ORANGE, GOLD, DARK, STEEL, WOOD, SAND = (0.66, 0.030, 0.022), (0.02, 0.30, 0.33), (0.025, 0.080, 0.200), (0.85, 0.27, 0.02), (0.80, 0.50, 0.08), (0.025, 0.028, 0.034), (0.55, 0.56, 0.56), (0.36, 0.21, 0.10), (0.60, 0.445, 0.265)
LEAF = [(0.10, 0.25, 0.035), (0.15, 0.31, 0.045), (0.065, 0.19, 0.035), (0.21, 0.31, 0.05)]
CARS = [RED, (0.02, 0.36, 0.42), (0.86, 0.50, 0.02), WHITE, (0.03, 0.12, 0.42), ORANGE, (0.05, 0.05, 0.06), (0.28, 0.58, 0.44), (0.62, 0.60, 0.56)]
SHIRT = [CORAL, WHITE, TEAL, GOLD, NAVY, (0.40, 0.65, 0.60), RED, CREAM]
BROWN = [(0.52, 0.30, 0.19), (0.27, 0.15, 0.09), (0.62, 0.40, 0.27), (0.40, 0.22, 0.13)]
DECO, BALCONY, GLASS, MOTEL, VILLA, POOL, MURAL, FAR = range(8)
CELL = {DECO: (12.5, 10.5), BALCONY: (13, 9), GLASS: (8, 9), MOTEL: (24, 14), VILLA: (13, 12), FAR: (20, 14)}


# ---- where things are
def shore(y):
    """How far out (x) the sand reaches, the same line as in light_programs.py (floorKind 10), and its slope"""
    return 395 + 14 * np.sin(y * .012 + .5) + 7 * np.sin(y * .029), .168 * np.cos(y * .012 + .5) + .203 * np.cos(y * .029)


def level(x, y):
    """The height of the still sea; far out it is the same all around, so that the horizon is straight"""
    f, d = shore(y)
    s, q = (x - f) / np.sqrt(1 + d * d), np.hypot(x, y)
    w = np.clip((q - 700) / 1900, 0, 1)
    w = w * w * (3 - 2 * w) * np.clip(s / 500, 0, 1)
    return 0.07 * ((1 - w) * s + w * (q * 0.98 - 330))


def bay(y):
    """The height of the water in the marina"""
    return 0.6 + 0.045 * max(y - 324, 0)


def free(x, y):
    """Where the ground carries something"""
    return (x > -258) & (x < 330) & (y > -258) & (y < 300)


# ---- shapes
def outline(u0, u1, d0, d1, r=(0, 0, 0, 0), n=5):
    """The edge of a house seen from above, corners rounded by r (front left, front right, back right, back left)"""
    out = []
    for q, c, a in zip(r, ((u0, d0, 1, 1), (u1, d0, -1, 1), (u1, d1, -1, -1), (u0, d1, 1, -1)), (math.pi, 1.5 * math.pi, 0, 0.5 * math.pi)):
        if q <= 0:
            out.append(c[:2])
            continue
        out += [(c[0] + c[2] * q + q * math.cos(t), c[1] + c[3] * q + q * math.sin(t)) for t in np.linspace(a, a + math.pi / 2, n + 1)]
    return np.array(out, float)


def grown(Q, by):
    """The same edge, further out"""
    a, c = Q - np.roll(Q, 1, 0), np.roll(Q, -1, 0) - Q
    n = lambda v: np.stack([v[:, 1], -v[:, 0]], 1) / (np.linalg.norm(v, axis=1)[:, None] + 1e-9)
    m = n(a) + n(c)
    return Q + by * 2 * m / np.maximum((m * m).sum(1), 0.5)[:, None]


def shell(b, at, Q, z0, z1, kind, color, seed=0, cell=None, skip=(), **k):
    """Walls along an edge on which the light program paints; windows run on around soft corners"""
    n, (cw, ch) = len(Q), cell or CELL[kind]
    D = np.roll(Q, -1, 0) - Q
    L = np.linalg.norm(D, axis=1)
    N = np.stack([D[:, 1], -D[:, 0]], 1) / (L[:, None] + 1e-9)
    hard = np.array([np.dot(N[i - 1], N[i]) < 0.7 for i in range(n)])               # is there a corner before piece i
    first = int(np.argmax(hard)) if hard.any() else 0
    order, runs = [(first + i) % n for i in range(n)], []
    for i in order:
        if hard[i] or not runs:
            runs.append([])
        runs[-1].append(i)
    rows, base = max(int(round((z1 - z0) / ch)), 1), np.array(at(0, 0, 0))
    turn = lambda v: np.array(at(v[0], v[1], 0)) - base
    for j, run in enumerate(runs):
        if j in skip:
            continue
        long = L[run].sum()
        cols = max(int(round(long / cw)), 1)
        c, s = (min(long / cols, 25.4), min((z1 - z0) / rows, 25.4)), 0.0
        for m, i in enumerate(run):
            p, q, u0, u1 = Q[i], Q[(i + 1) % n], s / long * cols, (s + L[i]) / long * cols
            s += L[i]
            C.paint(b, [at(p[0], p[1], z0), at(q[0], q[1], z0), at(q[0], q[1], z1), at(p[0], p[1], z1)], color, (u0, u1), (0, rows), 60, 32 * kind + int(seed) % 32, c, **k)
            if len(run) > 1:
                na, nb = N[i] + (N[run[m - 1]] if m else 0), N[i] + (N[run[m + 1]] if m + 1 < len(run) else 0)
                f = np.array([turn(v / np.linalg.norm(v)) for v in (na, nb, nb, na)])
                b.v[-1]["normal"][:, :3] = np.round(f * 127)


def top(b, at, Q, z, color, **k):
    """A flat lid"""
    c = Q.mean(0)
    P = [at(c[0], c[1], z)] + [at(p[0], p[1], z) for p in Q]
    b.add(P, np.tile((0, 0, 1.0), (len(P), 1)), [(0, 1 + i, 1 + (i + 1) % len(Q)) for i in range(len(Q))], color, **k)


def prism(b, at, Q, z0, z1, color, lid=None, to=None, **k):
    """A body with straight walls; to = another edge for its upper end"""
    T = Q if to is None else to
    for i in range(len(Q)):
        j = (i + 1) % len(Q)
        b.quad([at(*Q[i], z0), at(*Q[j], z0), at(*T[j], z1), at(*T[i], z1)], color, **k)
    top(b, at, T, z1, color if lid is None else lid, **k)


def rim(b, at, Q, z, high, by, color, only=None, under=True, **k):
    """A ledge that runs around a house (only = just these pieces of the edge)"""
    G, n = grown(Q, by), len(Q)
    for i in range(n) if only is None else only:
        j = (i + 1) % n
        b.quad([at(*G[i], z), at(*G[j], z), at(*G[j], z + high), at(*G[i], z + high)], color, shade=1.0, **k)
        b.quad([at(*G[i], z + high), at(*G[j], z + high), at(*Q[j], z + high), at(*Q[i], z + high)], color, shade=1.0, **k)
        if under:
            b.quad([at(*Q[i], z), at(*Q[j], z), at(*G[j], z), at(*G[i], z)], np.array(color) * 0.8, shade=0.7, **k)


def slab(b, at, u0, u1, d0, d1, z0, z1, color, **k):
    C.slab(b, at, u0, u1, d0, d1, z0, z1, color, **dict(dict(bottom=z0 > 1.5), **k))


PALMS = [(1.0, 0.0, 1.0, (0.135, 0.31, 0.035)), (0.74, 0.30, 0.70, (0.075, 0.255, 0.075)), (1.16, -0.16, 1.22, (0.175, 0.31, 0.035)), (0.86, 0.12, 1.45, (0.165, 0.285, 0.060))]      # crown, how steep, how much the leaves hang, colour


def palm(b, p, tall, r, crown=0.34, fine=0.6, lean=None, bow=None, n=None, kind=None):
    """A tall slim palm: a thin trunk and a crown of leaves, made of many blades; four kinds that differ in crown, colour and trunk"""
    kind = int(r.integers(4)) if kind is None else kind
    big, steep, hang, hue = PALMS[kind]
    crown *= big
    p, a = np.asarray(p, float), r.uniform(0, 6.28) if lean is None else lean
    rings, sides = (6, 6) if fine > 0.7 else (4, 4) if fine > 0.4 else (3, 3)
    bow, t = tall * (r.uniform(0.02, 0.12) if bow is None else bow), np.linspace(0, 1, rings)
    way = p + np.stack([bow * t ** 1.8 * math.cos(a), bow * t ** 1.8 * math.sin(a), tall * t], 1)
    ang, tone = np.linspace(0, 2 * math.pi, sides + 1), np.array(((0.40, 0.33, 0.25), (0.56, 0.52, 0.45), (0.38, 0.27, 0.17), (0.46, 0.35, 0.23))[kind]) * r.uniform(0.85, 1.2)
    R = tall * (0.010 + 0.006 * (1 - t) + 0.014 * np.exp(-t * 16)) + 0.30
    B.sheet(b, way[:, None, :] + R[:, None, None] * np.stack([np.cos(ang), np.sin(ang), 0 * ang], 1)[None], tone, pattern=33, id=4, shade=1.4)
    v = b.v[-1]
    v["normal"][:, 0], v["normal"][:, 1], v["normal"][:, 2] = np.tile(np.cos(ang) * 127, rings), np.tile(np.sin(ang) * 127, rings), 0
    up_, V, N, K = way[-1], [], [], []
    leaves, blades = n or int(9 + 5 * fine), max(int(11.5 * fine), 4)
    b.ball(up_ - (0, 0, tall * 0.012), R[-1] * 2.0, (0.20, 0.24, 0.05), 6, squash=1.6, shade=1.0)
    for i in range(leaves):
        b0, up, old = a + i * 2.39996, 1.15 + steep - 1.55 * (i / leaves) + r.uniform(-0.12, 0.12), i / leaves
        d, m, long = np.array((math.cos(b0), math.sin(b0), 0)), np.array((-math.sin(b0), math.cos(b0), 0)), tall * crown * r.uniform(0.88, 1.12) + 4
        s, fall = (np.arange(blades) + 0.6) / blades, r.uniform(0.62, 0.90) * hang
        spot = lambda q: up_ + long * (d * (q * math.cos(up * 0.75))[:, None] + np.outer(q * math.sin(up) - fall * q * q, (0, 0, 1)))
        A, E = spot(s - 0.56 / blades), spot(s + 0.56 / blades)
        T = (E - A) / np.linalg.norm(E - A, axis=1)[:, None]
        size = long * 0.34 * np.sin(math.pi * (0.10 + 0.84 * s)) ** 0.75
        green = np.array(hue) * (1 - 0.25 * old) + np.array((0.14, 0.08, 0.0)) * old * r.uniform(0.2, 1)
        for f in (-1, 1):
            w = T * 0.62 + f * m * 0.85 - np.array((0, 0, 1)) * (0.18 + 0.45 * old + 0.3 * s[:, None])
            tip = (A + E) / 2 + w / np.linalg.norm(w, axis=1)[:, None] * size[:, None]
            V.append(np.stack([A, E, tip], 1).reshape(-1, 3))
            N.append(np.repeat((np.array((0, 0, 0.85)) + f * m * 0.40 + d * 0.35)[None], 3 * blades, 0))
            K.append((green * (r.uniform(0.75, 1.2, blades)[:, None, None] * np.array((0.62, 0.62, 1.25))[None, :, None])).reshape(-1, 3))
    V = np.vstack(V)
    b.add(V, np.vstack(N), np.arange(len(V)), np.vstack(K), rough=0.8, pattern=21, shade=1.45)


def fan_palm(b, p, size, r, n=9):
    """A low plant with leaves like open hands"""
    p = np.asarray(p, float)
    for i in range(n):
        a, up = i * 2.4 + r.uniform(-0.2, 0.2), 0.35 + 0.75 * ((i * 5) % n) / n
        d, m = np.array((math.cos(a) * math.cos(up), math.sin(a) * math.cos(up), math.sin(up))), np.array((-math.sin(a), math.cos(a), 0))
        c = p + d * size * 0.45
        g = np.linspace(-1.35, 1.35, 6)
        P = [c] + [c + (d * math.cos(q) + m * math.sin(q)) * size * 0.62 * (1 - 0.10 * abs(q)) - np.array((0, 0, 1)) * size * 0.10 * q * q for q in g]
        b.add(P, np.tile(np.cross(d, m) + (0, 0, 0.6), (7, 1)), [(0, j, j + 1) for j in range(1, 6)], [np.array(LEAF[i % 4]) * 0.6] + [np.array(LEAF[i % 4]) * (1.35 if j % 2 else 0.95) for j in range(6)], pattern=21, rough=0.7)
        b.add([p, p + m * size * 0.03, c], np.tile((0, 0, 1.0), (3, 1)), [(0, 1, 2)], LEAF[1])


ROUND = 0                                                              # close_palm.py asks for rounder bushes


def bush(b, p, s, color=None, n=5, squash=0.75):
    n = max(n, ROUND)
    b.ball(np.asarray(p, float) + (0, 0, s * 0.35), s, np.array(LEAF[b.rng.integers(4)] if color is None else color) * b.rng.uniform(0.85, 1.2), n, bumps=0.25, squash=squash, pattern=21, rough=0.9)


def flowers(b, p, s, color=(0.80, 0.14, 0.07), n=5):
    """A bush full of blossoms"""
    bush(b, p, s, LEAF[2])
    for i in range(n):
        a, h = i * 2.4, 0.15 + 0.8 * ((i * 3) % n) / n
        b.ball(np.asarray(p, float) + (s * 0.85 * math.cos(a) * math.sqrt(1 - h * h * 0.8), s * 0.85 * math.sin(a) * math.sqrt(1 - h * h * 0.8), s * 0.35 + s * 0.68 * h), s * 0.27, np.array(color) * b.rng.uniform(0.8, 1.2), 5, bumps=0.3, pattern=21)


def figure(b, x, y, z, turn, how="stand", shirt=None, h=5.0, shorts=None, skin=None, fine=0):
    """A person: stand, walk, run, sit, skate, lie"""
    r, k = b.rng, h / 5.0
    shirt, shorts, skin = SHIRT[r.integers(8)] if shirt is None else shirt, (NAVY, CREAM, TEAL, CORAL, DARK)[r.integers(5)] if shorts is None else shorts, BROWN[r.integers(4)] if skin is None else skin
    c, s = math.cos(turn), math.sin(turn)
    P = lambda u, v, w: (x + (c * u - s * v) * k, y + (s * u + c * v) * k, z + w * k)
    if how == "lie":
        b.bar(P(-0.6, 0, 0.45), P(1.1, 0, 0.55), 0.55 * k, shirt, 5)
        for q in (-1, 1):
            b.bar(P(-0.6, q * 0.3, 0.45), P(-2.6, q * 0.4, 0.35), 0.24 * k, skin, 4)
            b.bar(P(1.0, q * 0.5, 0.6), P(1.7, q * 0.8, 0.5), 0.17 * k, skin, 4)
        b.ball(P(1.75, 0, 0.75), 0.45 * k, skin, 6)
        return
    low = {"sit": 1.15, "skate": 2.0}.get(how, 2.35)
    step = {"stand": 0.12, "walk": 0.62, "run": 1.0, "sit": 0, "skate": 0.7}[how]
    for q in (-1, 1):
        hip, knee, foot = P(0, q * 0.28, low), P(q * step * 0.6 + 0.15, q * 0.30, low * 0.55), P(q * step - (0.5 if how == "run" and q < 0 else 0), q * 0.32, 0.7 if how == "run" and q < 0 else 0.1)
        if how == "sit":
            knee, foot = P(1.2, q * 0.32, low), P(1.3, q * 0.32, 0.0)
        b.bar(hip, knee, 0.30 * k, shorts, 5 if fine else 3)
        b.bar(knee, foot, 0.21 * k, skin, 4 if fine else 3)
    f = 0.35 if how in ("run", "skate") else 0.08
    a, e = np.array(P(0, 0, low - 0.1)), np.array(P(f, 0, low + 1.65))
    if fine:
        b.bar(a, a + (e - a) * 0.45, 0.48 * k, shirt, 6)
    b.lathe(a + (e - a) * (0.45 if fine else 0.35), [(0.48 * k, 0 if fine else -0.6 * k), (0.62 * k, 0.6 * k), (0.12 * k, 1.1 * k)], shirt, 6 if fine else 5, turn=turn, squash=1.25)
    for q in (-1, 1):
        sh, el = P(f * 0.9, q * 0.68, low + 1.45), P(f + q * step * -0.45, q * 0.90, low + 0.75)
        hand = P(f + 0.35 - q * step * 0.35, q * 0.80, low + (0.55 if how != "run" else 1.0))
        if fine:
            b.bar(sh, el, 0.17 * k, shirt if q > 0 else skin, 4)
            b.bar(el, hand, 0.14 * k, skin, 4)
        else:
            b.bar(sh, hand, 0.17 * k, skin, 3)
    b.ball(P(f * 1.2, 0, low + 2.25), 0.46 * k, skin, 8 if fine else 5, squash=1.12)
    b.ball(P(f * 1.2 - 0.10, 0, low + 2.42), 0.47 * k, ((0.03, 0.02, 0.015), (0.16, 0.08, 0.03), (0.50, 0.34, 0.12), CORAL, WHITE)[r.integers(5)], 6 if fine else 5, squash=0.85)


def wheel(b, f, x, y, z, r, wide, fine=1):
    """f(x, y, z) -> place; y tells the side"""
    s = 1 if y > 0 else -1
    a, e = np.array(f(x, y - s * wide, z)), np.array(f(x, y, z))
    n = 12 if fine else 8
    if fine:
        b.bar(a, e, r, DARK, n, rough=0.8)
    C.disc(b, e, e - a, r, DARK, n)
    d = (e - a) / np.linalg.norm(e - a)
    C.disc(b, e + d * 0.02, d, r * 0.64, STEEL, 8 if fine else 5, rough=0.25, metal=1.0 if fine else 0.0)


def auto(b, at, turn, color, kind="open", fine=1, s=1.0, driver=True):
    """Our own cars: open (a low sports car), coupe, wedge, cruiser (long, with fins), suv, van"""
    c_, s_, p, r = math.cos(turn), math.sin(turn), np.asarray(at, float), b.rng
    L, W, H = {"open": (5.3, 2.35, 2.05), "coupe": (5.3, 2.35, 2.05), "wedge": (5.4, 2.5, 1.85), "cruiser": (6.6, 2.55, 2.25), "suv": (5.3, 2.45, 2.75), "van": (6.0, 2.5, 2.4)}[kind]
    f = lambda x, y, z: (p[0] + s * (c_ * x - s_ * y), p[1] + s * (s_ * x + c_ * y), p[2] + s * z)
    t = np.array((-1, -0.95, -0.72, -0.35, 0.05, 0.40, 0.78, 0.96, 1.0))
    wide = np.array((0.80, 0.93, 1.0, 0.95, 0.94, 0.96, 0.99, 0.86, 0.66)) * W
    high = {"open": (0.78, 1.0, 1.02, 0.86, 0.84, 0.86, 0.78, 0.56, 0.42), "coupe": (0.78, 1.0, 1.02, 0.90, 0.88, 0.86, 0.78, 0.56, 0.42), "wedge": (0.98, 1.08, 1.04, 0.92, 0.84, 0.72, 0.56, 0.40, 0.32), "cruiser": (0.85, 1.05, 0.98, 0.88, 0.88, 0.88, 0.86, 0.78, 0.66), "suv": (0.90, 1.0, 1.0, 0.98, 0.98, 0.96, 0.92, 0.82, 0.62), "van": (0.9, 1.0, 1.0, 1.0, 1.0, 1.0, 0.94, 0.8, 0.6)}[kind]
    high = np.array(high) * H
    y = np.array((-0.86, -1.0, -0.97, -0.80, 0, 0.80, 0.97, 1.0, 0.86))
    arch = 0.62
    P = np.array([[f(t[i] * L, y[j] * wide[i], (arch, H * 0.45, high[i] * 0.86, high[i], high[i] * 1.03, high[i], high[i] * 0.86, H * 0.45, arch)[j]) for j in range(9)] for i in range(9)])
    if fine:
        B.sheet(b, P, color, away=np.array(f(0, 0, 0.4 * H)), rough=0.25, coat=0.9, shade=0.92)
    else:
        B.sheet(b, P[[0, 2, 4, 6, 8]][:, [0, 1, 3, 5, 7, 8]], color, away=np.array(f(0, 0, 0.4 * H)), rough=0.25, coat=0.9, shade=0.92)
    for i, e in ((0, -1), (8, 1)):
        m = P[i].mean(0)
        b.add(np.vstack([[m], P[i]]), np.tile(np.array(f(e, 0, 0.1)) - f(0, 0, 0), (10, 1)), [(0, j, j + 1) for j in range(1, 9)], np.array(color) * 0.8, rough=0.3, coat=0.7)
    b.quad([f(-L * 0.9, -W * 0.9, 0.55), f(-L * 0.9, W * 0.9, 0.55), f(L * 0.9, W * 0.9, 0.55), f(L * 0.9, -W * 0.9, 0.55)], DARK, shade=0.2)
    for x in (-0.62, 0.62):
        for q in (-1, 1):
            wheel(b, f, x * L, q * W * 1.02, 0.98 if kind != "wedge" else 0.92, 0.98 if kind != "suv" else 1.12, 0.7, fine)
    glass, z = dict(color=(0.03, 0.055, 0.065), rough=0.06, coat=1.0), H * 0.86
    def cabin(x0, x1, x2, x3, hi, col, w=0.84, w2=0.66):
        lo_, up_ = [(x0, z), (x1, hi), (x2, hi), (x3, z)], W
        for q in (-1, 1):
            G = [f(x0 * L, q * w * W, z), f(x3 * L, q * w * W, z), f(x2 * L, q * w2 * W, hi), f(x1 * L, q * w2 * W, hi)]
            b.quad(G if q < 0 else G[::-1], **glass)
        for (a0, z0), (a1, z1), v0, v1, g in ((lo_[0], lo_[1], w, w2, 1), (lo_[1], lo_[2], w2, w2, 0), (lo_[2], lo_[3], w2, w, 1)):
            G = [f(a0 * L, v0 * W, z0), f(a0 * L, -v0 * W, z0), f(a1 * L, -v1 * W, z1), f(a1 * L, v1 * W, z1)]
            b.quad(G, **(glass if g else dict(color=col, rough=0.3, coat=0.8)))
        if fine:
            for q in (-1, 1):
                b.bar(f(x0 * L, q * w * W, z), f(x1 * L, q * w2 * W, hi), 0.10 * s, col, 4)
                b.bar(f(x3 * L, q * w * W, z), f(x2 * L, q * w2 * W, hi), 0.10 * s, col, 4)
                m = (x1 + x2) / 2 - 0.02
                b.bar(f(m * L, q * w * W * 1.01, z), f(m * L, q * w2 * W * 1.01, hi), 0.10 * s, col, 4)
    if kind in ("open", "cruiser"):
        a, e = (-0.36, 0.14) if kind == "open" else (-0.40, 0.12)
        z1 = H * 0.90
        b.quad([f(a * L, -W * 0.70, z1), f(e * L, -W * 0.70, z1), f(e * L, W * 0.70, z1), f(a * L, W * 0.70, z1)], (0.05, 0.035, 0.03), rough=0.9)
        for q in (-1, 1):
            C.slab(b, lambda u, d, z_: f(u, d, z_), a * L + 0.35, a * L + 0.95, q * W * 0.36 - 0.65, q * W * 0.36 + 0.65, z1, z1 + 0.95, (0.60, 0.36, 0.20) if kind == "open" else WHITE, rough=0.6)
        G = [f(e * L, -W * 0.80, z1), f(e * L, W * 0.80, z1), f((e - 0.10) * L, W * 0.70, z1 + 1.05), f((e - 0.10) * L, -W * 0.70, z1 + 1.05)]
        b.quad(G, (0.20, 0.32, 0.34), rough=0.05, coat=1.0)
        b.bar(G[2], G[3], 0.09 * s, STEEL, 4, rough=0.2, metal=1.0)
        if driver:
            for q in (1,) if r.random() < 0.4 else (1, -1):
                x, v = a * L + 1.35, q * W * 0.36
                col, sk = SHIRT[r.integers(8)], BROWN[r.integers(4)]
                b.lathe(f(x, v, z1 - 0.1), [(0.55 * s, 0), (0.60 * s, 0.75 * s), (0.2 * s, 1.1 * s)], col, 6)
                b.ball(f(x, v, z1 + 1.45), 0.44 * s, sk, 6)
                b.ball(f(x - 0.12, v, z1 + 1.60), 0.44 * s, ((0.03, 0.02, 0.015), (0.42, 0.26, 0.08), WHITE)[r.integers(3)], 6, squash=0.8)
        if kind == "cruiser":
            for q in (-1, 1):
                b.add([f(-0.98 * L, q * W * 0.86, H * 0.98), f(-0.98 * L, q * W * 0.80, H * 1.36), f(-0.45 * L, q * W * 0.90, H * 0.90)], np.tile(np.array(f(0, q, 0.2)) - f(0, 0, 0), (3, 1)), [(0, 1, 2)], color, rough=0.25, coat=0.8)
    elif kind == "coupe":
        cabin(-0.72, -0.30, 0.06, 0.38, H * 1.42, color)
    elif kind == "wedge":
        cabin(-0.80, -0.28, 0.02, 0.50, H * 1.42, color)
        if fine:
            for q in (-1, 1):
                b.bar(f(-0.86 * L, q * W * 0.6, H), f(-0.92 * L, q * W * 0.6, H * 1.32), 0.10 * s, DARK, 4)
            b.quad([f(-1.0 * L, -W * 0.85, H * 1.34), f(-0.84 * L, -W * 0.85, H * 1.30), f(-0.84 * L, W * 0.85, H * 1.30), f(-1.0 * L, W * 0.85, H * 1.34)], color, rough=0.3, coat=0.8)
    elif kind == "suv":
        cabin(-0.96, -0.86, 0.18, 0.40, H * 1.60, color, 0.92, 0.80)
        for q in (-1, 1) if fine else ():
            b.bar(f(-0.8 * L, q * W * 0.62, H * 1.68), f(0.1 * L, q * W * 0.62, H * 1.68), 0.10 * s, DARK, 4)
    else:
        C.slab(b, lambda u, d, z_: f(u, d, z_), -0.97 * L, 0.42 * L, -W * 0.92, W * 0.92, z, H * 2.25, WHITE, rough=0.4)
        cabin(0.42, 0.42, 0.56, 0.80, H * 1.9, color, 0.90, 0.84)
    for x, light in ((1.0, (1.5, 1.25, 0.8)), (-1.0, (0.75, 0.03, 0.02))):
        i = 7 if x > 0 else 1
        for q in (-1, 1):
            zz = high[i] * (0.80 if x > 0 else 0.76)
            b.quad([f(x * L * 1.004, q * W * 0.62 - 0.42, zz - 0.22), f(x * L * 1.004, q * W * 0.62 + 0.42, zz - 0.22), f(x * L * 0.985, q * W * 0.62 + 0.42, zz + 0.16), f(x * L * 0.985, q * W * 0.62 - 0.42, zz + 0.16)], light, pattern=255)


def scooter(b, x, y, turn, color, rider=True, s=1.0):
    c, n = math.cos(turn), math.sin(turn)
    f = lambda u, v, z: (x + s * (c * u - n * v), y + s * (n * u + c * v), s * z)
    for u in (-1.7, 1.7):
        b.bar(f(u, -0.18, 0.62), f(u, 0.18, 0.62), 0.62 * s, DARK, 10)
        for v in (-0.2, 0.2):
            C.disc(b, np.array(f(u, v, 0.62)), np.array(f(0, v, 0)) - f(0, 0, 0), 0.62 * s, DARK, 10)
    g = lambda u, v, z: f(u, v, z)
    prism(b, g, np.array([(-2.2, -0.45), (-0.4, -0.55), (-0.4, 0.55), (-2.2, 0.45)]), 0.8, 2.0, color, rough=0.3, coat=0.8)
    prism(b, g, np.array([(-2.1, -0.42), (-0.3, -0.45), (-0.3, 0.45), (-2.1, 0.42)]), 2.0, 2.3, (0.10, 0.06, 0.04))
    b.quad([f(-0.4, -0.5, 0.75), f(1.2, -0.5, 0.75), f(1.2, 0.5, 0.75), f(-0.4, 0.5, 0.75)], DARK)
    b.quad([f(1.15, -0.62, 0.7), f(1.15, 0.62, 0.7), f(0.85, 0.42, 2.7), f(0.85, -0.42, 2.7)][::-1], color, rough=0.3, coat=0.8)
    b.bar(f(1.7, 0, 0.7), f(0.9, 0, 3.1), 0.14 * s, STEEL, 5, rough=0.3)
    b.bar(f(0.85, -0.85, 3.1), f(0.85, 0.85, 3.1), 0.12 * s, DARK, 5)
    b.ball(f(1.15, 0, 2.75), 0.3 * s, (1.4, 1.2, 0.8), 6, pattern=255)
    if rider:
        figure(b, *f(-1.0, 0, 0)[:2], 1.15 * s, turn, "sit", h=4.6 * s)


def shade(b, p, high, wide, one, two=WHITE, n=8, lean=0.0, r_=None):
    """A sunshade: a pole and a cloth in two colours"""
    p = np.asarray(p, float)
    a0 = b.rng.uniform(0, 6.28) if r_ is None else r_
    tip, d = p + (lean * high * math.cos(a0), lean * high * math.sin(a0), high), np.array((math.cos(a0), math.sin(a0), 0)) * lean
    b.bar(p, tip, 0.22 + high * 0.006, WHITE, 5, rough=0.4)
    a = np.linspace(0, 2 * math.pi, n + 1)
    E = np.stack([tip[0] + wide * np.cos(a), tip[1] + wide * np.sin(a), tip[2] - wide * 0.36 - wide * (np.cos(a) * d[0] + np.sin(a) * d[1])], 1)
    for i in range(n):
        m = (E[i] + E[i + 1]) / 2 - tip
        N = np.array((m[0], m[1], wide * 1.5))
        col = one if i % 2 else two
        b.add([tip, E[i], E[i + 1]], np.tile(N, (3, 1)), [(0, 1, 2)], col, rough=0.8, shade=1.0)
        b.quad([E[i] - (0, 0, wide * 0.10), E[i + 1] - (0, 0, wide * 0.10), E[i + 1], E[i]], np.array(col) * 0.9, rough=0.8, shade=1.0)


def lounger(b, x, y, turn, color, z=0.0, person=False):
    at = B.Here(b, (x, y, z), turn)
    at.box(-1.0, 0, 1.1, (6.4, 3.0, 0.35), WHITE, rough=0.5)
    at.quad([(-4.2, -1.3, 1.5), (2.1, -1.3, 1.5), (2.1, 1.3, 1.5), (-4.2, 1.3, 1.5)], color, rough=0.9)
    at.quad([(2.1, -1.5, 1.4), (4.6, -1.5, 3.4), (4.6, 1.5, 3.4), (2.1, 1.5, 1.4)], color, rough=0.9)
    for u in (-3.6, 1.8):
        for v in (-1.2, 1.2):
            at.bar((u, v, 0), (u, v, 1.2), 0.16, WHITE, 4)
    if person:
        figure(b, x + math.cos(turn) * 0.6, y + math.sin(turn) * 0.6, z + 1.3, turn, "lie", h=5.0)


def table(b, x, y, z, color, two=WHITE, people=True, high=10.5, wide=5.2):
    """A table with a sunshade and guests"""
    b.cylinder((x, y, z), 0.25, 2.4, STEEL, 5)
    b.cylinder((x, y, z + 2.4), 2.0, 0.25, WHITE, 10, rough=0.4)
    shade(b, (x, y, z), high, wide, color, two)
    for i in range(3):
        a = i * 2.1 + x
        px, py = x + 3.1 * math.cos(a), y + 3.1 * math.sin(a)
        b.cylinder((px, py, z), 0.8, 1.3, color, 6)
        if people and i == int(x) % 3:
            figure(b, px, py, z + 0.3, a + math.pi, "sit", h=4.6)


# ---- houses
def front_of(Q, n):
    """The pieces of an edge that are seen from the front"""
    return [i for i in range(len(Q)) if i < 2 * n + 1]


def fins(b, at, u, d, z0, z1, n, gap, out, color, wide=1.1):
    """Upright ribs before a wall, round at their upper end"""
    for i in range(n):
        x = u + (i - (n - 1) / 2) * gap
        slab(b, at, x - wide / 2, x + wide / 2, d - out, d, z0, z1 - (abs(i - (n - 1) / 2)) * gap * 0.9, color, rough=0.6, shade=1.0)


def porthole(b, at, u, d, z, r, trim=WHITE):
    n = np.array(at(0, -1, 0)) - np.array(at(0, 0, 0))
    C.disc(b, np.array(at(u, d - 0.25, z)), n, r * 1.35, trim, 14, shade=1.0)
    C.disc(b, np.array(at(u, d - 0.45, z)), n, r, (0.03, 0.09, 0.11), 12, rough=0.06, coat=1.0)


def hotel(b, at, u0, u1, n, color, trim=WHITE, seed=0, mid="tower", r=(9, 9), deep=58, base=13.0, ch=10.5, accent=TEAL, full=True, terrace=True, icon=6):
    """A hotel of the thirties: soft corners, ledges like eyebrows over the windows, something special in its middle"""
    parts, Q, w, z = 5, None, u1 - u0, base
    Q = outline(u0, u1, 0, deep, (r[0], r[1], 0, 0), parts)
    front = [i for i in range(len(Q)) if Q[i][1] < deep * 0.6 and Q[(i + 1) % len(Q)][1] < deep * 0.6]
    shell(b, at, Q, 0, base, VILLA, np.array(trim) * 0.92, seed, (12, base))
    h = base + n * ch
    shell(b, at, Q, base, h, DECO, color, seed, (12.5, ch))
    rim(b, at, Q, base - 0.6, 1.5, 3.4, trim, front)
    if full:
        for i in range(n):
            rim(b, at, Q, base + ch * (i + 0.775), 0.8, 1.5, trim, front)
    c = (u0 + u1) / 2
    rim(b, at, Q, h, 2.6, 0.7, trim)
    b.quad([at(u0, 0, h + 1.2), at(u1, 0, h + 1.2), at(u1, deep, h + 1.2), at(u0, deep, h + 1.2)], np.array(CREAM) * 0.6, pattern=3)
    if mid == "tower":                                                 # steps that climb to a mast, ribs before them
        t = w * 0.13
        for i, (q, up) in enumerate(((1.0, 5), (0.74, 10), (0.46, 15))):
            slab(b, at, c - t * q, c + t * q, -2.4 + i * 0.6, 16, base + 1, h + up, trim if i % 2 else color, rough=0.8, shade=1.0)
        fins(b, at, c, -2.0, base + 1, h + 20, 3, t * 0.52, 2.0, accent if i % 2 else trim)
        b.bar(at(c, 0, h + 14), at(c, 0, h + 32), 0.4, trim, 5)
        b.ball(at(c, 0, h + 32), 1.0, GOLD, 8, rough=0.3)
        for i in range(n):
            for q in (-1, 1):
                porthole(b, at, c + q * t * 0.76, -2.4, base + ch * (i + 0.52), 1.5, trim)
    elif mid == "drum":                                                # a half round tower full of glass
        P = [(c + w * 0.15 * math.cos(q), -w * 0.10 * math.sin(q) + 1) for q in np.linspace(math.pi, 0, 11)] + [(c + w * 0.15, 14), (c - w * 0.15, 14)]
        P = np.array(P)
        shell(b, at, P, base, h + 9, VILLA, trim, seed + 3, (6, ch))
        for i in range(n + 1):
            rim(b, at, P, base + ch * (i + 0.8), 1.1, 1.0, color, range(10))
        rim(b, at, P, h + 9, 2, 1.8, trim)
        top(b, at, grown(P, 1.8), h + 11, trim)
        top(b, at, P * (0.6, 0.6) + (c * 0.4, 2), h + 14, accent)
        prism(b, at, P * (0.6, 0.6) + (c * 0.4, 2), h + 11, h + 14.5, accent)
        b.bar(at(c, 3, h + 14), at(c, 3, h + 28), 0.35, trim, 5)
    elif mid == "blade":                                               # an upright sign that stands out, with round lamps
        s = u0 + w * 0.80
        slab(b, at, s - 1.5, s + 1.5, -10, 2, base + 4, h + 17, accent, rough=0.4, shade=1.0)
        slab(b, at, s - 1.9, s + 1.9, -10.6, -9.6, base + 3, h + 18, trim, shade=1.0)
        slab(b, at, s - 2.2, s + 2.2, -11, 3, h + 17, h + 18.6, trim, shade=1.0)
        for e in (-1, 1):
            for i in range(int((h + 12 - base) / 6)):
                C.disc(b, np.array(at(s + e * 1.6, -5, base + 8 + 6 * i)), (np.array(at(1, 0, 0)) - np.array(at(0, 0, 0))) * e, 1.5, (1.25, 0.90, 0.48), 10, pattern=255)
        slab(b, at, c - w * 0.24, c + w * 0.14, -1.2, 12, h, h + 8, trim, shade=1.0)
        slab(b, at, c - w * 0.18, c + w * 0.08, -1.5, 12, h, h + 11.5, color, shade=1.0)
        for i in range(3):
            slab(b, at, c - w * 0.24, c + w * 0.14, -1.9, -1.2, h + 1.6 + 2.1 * i, h + 2.4 + 2.1 * i, accent, shade=1.0)
    elif mid == "round":                                               # the right corner is a tower with rings
        R = max(r[1], 14)
        P = np.array([(u1 - R + R * 1.06 * math.cos(q), R + R * 1.06 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 21)[:-1]])
        shell(b, at, P, h, h + 11, VILLA, trim, seed + 1, (7, 11), shade=1.0)
        rim(b, at, P, h + 11, 1.8, 2.4, trim)
        top(b, at, grown(P, 2.4), h + 12.8, trim, shade=1.0)
        for k, (q, a, e) in enumerate(((0.72, 12.8, 16.5), (0.42, 16.5, 21))):
            m = P.mean(0) + (P - P.mean(0)) * q
            prism(b, at, m, h + a, h + e, accent if k == 0 else trim, shade=1.0)
        b.bar(at(*P.mean(0), h + 20), at(*P.mean(0), h + 40), 0.4, trim, 5)
        b.ball(at(*P.mean(0), h + 24), 1.8, GOLD, 8, rough=0.3)
    else:                                                              # an attic with round windows and a wave on top
        t = np.linspace(-1, 1, 15)
        W_ = lambda x: 5 + 7.5 * (0.5 + 0.5 * math.cos(x * math.pi)) ** 0.8
        for x0, x1 in zip(t, t[1:]):
            a, e = c + x0 * w * 0.36, c + x1 * w * 0.36
            b.quad([at(a, -1.2, h), at(e, -1.2, h), at(e, -1.2, h + W_(x1)), at(a, -1.2, h + W_(x0))], color, shade=1.0)
            b.quad([at(a, -2.0, h + W_(x0)), at(e, -2.0, h + W_(x1)), at(e, 3, h + W_(x1)), at(a, 3, h + W_(x0))], trim, shade=1.0)
            b.quad([at(a, -2.0, h + W_(x0) - 1.3), at(e, -2.0, h + W_(x1) - 1.3), at(e, -2.0, h + W_(x1)), at(a, -2.0, h + W_(x0))], trim, shade=1.0)
        for i, q in enumerate((-0.2, 0, 0.2)):
            porthole(b, at, c + q * w, -1.2, h + (4.0 if i != 1 else 5.2), 1.7 if i != 1 else 2.5, trim)
        fins(b, at, c, 0, base + 1, h, 2, w * 0.62, 1.6, accent)
    # the sign over the door: a lit shape, not a word
    slab(b, at, c - 7, c + 7, -5.6, -4.8, base + 0.9, base + 1.7, trim, shade=1.0)
    C.picture(b, at, c - 2.6, c + 2.6, base + 1.6, base + 6.8, 64 + icon, np.array(accent), -5.2)
    for e in (-1, 1):
        for i in range(2):
            C.disc(b, np.array(at(c + e * (4.2 + 1.9 * i), -5.3, base + 2.9)), np.array(at(0, -1, 0)) - np.array(at(0, 0, 0)), 0.75, (1.3, 0.85, 0.35), 8, pattern=255)
    C.block(b, at, u0 + w * 0.12, u0 + w * 0.30, 22, 40, h + 1, h + 8, C.FAR, np.array(CREAM) * 0.8, 1, edge=0.3) if full else None
    if not terrace:
        return h
    slab(b, at, u0 + 1, u1 - 1, -19, 0, 0, 1.0, (0.50, 0.40, 0.29), pattern=3, shade=1.0)       # the terrace
    for a, e in ((u0 + 1, c - 6), (c + 6, u1 - 1)):
        slab(b, at, a, e, -19, -17.2, 1.0, 2.9, trim, shade=0.9)
        for x in np.arange(a + 1.5, e - 1, 4.2):
            bush(b, at(x, -18.1, 2.4), 1.7, None if (int(x) + seed) % 3 else (0.72, 0.13, 0.07), 5)
    for i, x in enumerate(np.linspace(u0 + 8, u1 - 8, max(int(w / 16), 3))):
        if abs(x - c) > 7:
            table(b, *at(x, -10 + 2.5 * (i % 2), 1.0), accent if seed % 2 else color, WHITE, i % 2 == 0, 10, 5.0)
    for e in (-1, 1):
        b.lathe(at(c + e * 6.4, -14.5, 1), [(1.4, 0), (1.9, 2.6), (1.5, 2.6)], trim, 8)
        fan_palm(b, at(c + e * 6.4, -14.5, 3.4), 4.2, b.rng, 7)
    return h


def tower(b, at, u, d, w, deep, h, kind, color, seed, how="plain", cell=None, n=3):
    """One high house: at u, d the middle of its front; how says what shape it has"""
    cell = cell or CELL[kind]
    white, r = np.array(WHITE), min(w, deep)
    if how == "steps":                                                 # terraces
        z = 0
        for i, (q, e) in enumerate(((1, 0.45), (0.80, 0.33), (0.56, 0.22))):
            Q = outline(u - w / 2 * q, u + w / 2 * q, d + (1 - q) * deep * 0.3, d + deep * q, (r * 0.16 * q,) * 4, n)
            shell(b, at, Q, z, z + h * e, kind, color, seed + i, cell, shade=1.0)
            z += h * e
            top(b, at, Q, z, np.array(CREAM) * 0.7, shade=1.0)
            rim(b, at, Q, z - cell[1] * 0.15, cell[1] * 0.4, w * 0.02, white)
            if i < 2:
                for e_ in (-1, 1):
                    bush(b, at(u + e_ * w * 0.45 * q, d + (1 - q) * deep * 0.3 + deep * 0.05, z), w * 0.045, None, 6)
        return
    if how == "oval":
        Q = np.array([(u + w / 2 * math.cos(t), d + deep / 2 + deep / 2 * math.sin(t)) for t in np.linspace(math.pi, 3 * math.pi, 6 * n + 1)[:-1]])
    elif how == "bow":                                                 # its front is bent
        t = np.linspace(-1, 1, 2 * n + 3)
        Q = np.array([(u + x * w / 2, d + deep * 0.30 * x * x) for x in t] + [(u + w / 2, d + deep), (u - w / 2, d + deep)])
    else:
        Q = outline(u - w / 2, u + w / 2, d, d + deep, (r * 0.22, r * 0.22, r * 0.12, r * 0.12) if how != "sharp" else (0,) * 4, n)
    shell(b, at, Q, 0, h, kind, color, seed, cell, shade=1.0)
    rim(b, at, Q, h - cell[1] * 0.2, cell[1] * 0.7, w * 0.025, white, under=how != "sharp")
    top(b, at, Q, h, np.array(CREAM) * 0.7, shade=1.0)
    m = Q.mean(0)
    if how == "crown":                                                 # a second, smaller house on top and a mast
        P = m + (Q - m) * 0.62
        shell(b, at, P, h, h * 1.10, GLASS, np.array(TEAL) * 1.2, seed + 1, cell, shade=1.0)
        rim(b, at, P, h * 1.10, cell[1] * 0.5, w * 0.05, white)
        top(b, at, P, h * 1.10, white, shade=1.0)
        b.bar(at(*m, h * 1.10), at(*m, h * 1.32), w * 0.012, white, 5, shade=1.0)
    elif how == "bow" or how == "oval":
        for i, q in enumerate((0.80, 0.55)):
            prism(b, at, m + (Q - m) * q, h + i * cell[1] * 0.7, h + (i + 1) * cell[1] * 0.7, white if i else np.array(color), shade=1.0)
    elif how == "gate":                                                # an open frame on the roof
        for q in (-0.42, 0.42):
            slab(b, at, u + q * w - w * 0.05, u + q * w + w * 0.05, d + deep * 0.1, d + deep * 0.9, h, h * 1.09, white, shade=1.0)
        slab(b, at, u - w * 0.50, u + w * 0.50, d + deep * 0.05, d + deep * 0.95, h * 1.09, h * 1.115, white, shade=1.0)
    elif how == "spire":                                               # it gets slimmer in three steps, a long needle
        for i, q in enumerate((0.78, 0.54, 0.30)):
            prism(b, at, m + (Q - m) * q, h * (1 + 0.07 * i), h * (1.07 + 0.07 * i), np.array(color) * 0.8 if kind != GLASS else white * 0.8, shade=1.0)
        b.bar(at(*m, h * 1.20), at(*m, h * 1.46), w * 0.022, white, 5, shade=1.0)
    elif how == "dome":                                                # a round copper roof
        for i in range(5):
            t0, t1 = i * math.pi / 10, (i + 1) * math.pi / 10
            prism(b, at, m + (Q - m) * 0.86 * max(math.cos(t0), 0.05), h + w * 0.42 * math.sin(t0), h + w * 0.42 * math.sin(t1), (0.10, 0.36, 0.33), to=m + (Q - m) * 0.86 * max(math.cos(t1), 0.03), shade=1.0)
        b.bar(at(*m, h + w * 0.40), at(*m, h + w * 0.66), w * 0.018, GOLD, 5, shade=1.0)
    elif how == "slope":                                               # its roof is one slanting plane of glass
        a, e, d0, d1, z = u - w * 0.44, u + w * 0.44, d + deep * 0.08, d + deep * 0.92, h + w * 0.62
        b.quad([at(a, d0, h), at(e, d0, h), at(e, d0, z), at(a, d0, h + w * 0.06)], (0.46, 0.23, 0.13), shade=1.0, rough=0.7)
        b.quad([at(a, d0, h + w * 0.06), at(e, d0, z), at(e, d1, z), at(a, d1, h + w * 0.06)], white, shade=1.0)
        b.quad([at(e, d0, h), at(e, d1, h), at(e, d1, z), at(e, d0, z)], np.array(color) * 0.9, shade=1.0)
    elif how == "sharp":
        slab(b, at, u - w * 0.3, u + w * 0.1, d + deep * 0.3, d + deep * 0.7, h, h + cell[1] * 0.9, white * 0.8, shade=1.0)


def hut(b, x, y, turn, one, two, trim=WHITE, how=0, s=1.0):
    """The house of the life guards: small, on legs, every one in other colours and with another roof"""
    p = lambda u, d, z: at_(u * s, d * s, z * s)
    at_ = C.frame(x, y, turn)
    z = 9.0
    for u in (-8, 8):
        for d in (0, 15):
            b.bar(p(u * 1.15, d + (d - 7) * 0.15, -0.5), p(u, d, z), 0.75 * s, trim, 6)
    for u in (-1, 1):
        b.bar(p(u * 8.8, -1, 1), p(u * 8, 15, z - 0.6), 0.35 * s, trim, 4)
    b.bar(p(-9, -0.6, 1), p(8, 0, z - 0.6), 0.35 * s, trim, 4)
    slab(b, p, -11, 11, -7, 17, z, z + 1.1, WOOD, pattern=3, bottom=True)
    slab(b, p, -7.5, 7.5, 2, 15, z + 1.1, z + 13.5, one, shade=1.0)
    for i in range(5):                                                 # broad boards in a second colour
        slab(b, p, -7.8, 7.8, 1.8, 15.2, z + 1.4 + 2.5 * i, z + 2.6 + 2.5 * i, two, shade=1.0, top=False)
    slab(b, p, -5.6, 5.6, 1.5, 2, z + 5.6, z + 12.2, trim, shade=1.0)
    b.quad([p(-4.9, 1.4, z + 6.2), p(4.9, 1.4, z + 6.2), p(4.9, 1.4, z + 11.6), p(-4.9, 1.4, z + 11.6)], (0.03, 0.10, 0.12), rough=0.06, coat=1.0)
    slab(b, p, -0.4, 0.4, 1.1, 1.5, z + 6, z + 11.8, trim, shade=1.0)
    t = z + 13.5
    if how == 0:                                                       # a slanting roof that stands out
        P = lambda u, d, q: p(u, d, t + q + (4.4 if d < 0 else 0.6))
        b.quad([P(-10, -5, 0.9), P(10, -5, 0.9), P(10, 17, 0.9), P(-10, 17, 0.9)], two, shade=1.0)
        b.quad([P(-10, 17, 0), P(10, 17, 0), P(10, -5, 0), P(-10, -5, 0)], trim, shade=0.8)
        b.quad([P(-10, -5, 0), P(10, -5, 0), P(10, -5, 0.9), P(-10, -5, 0.9)], trim, shade=1.0)
        for u in (-10, 10):
            b.quad([P(u, -5, 0), P(u, 17, 0), P(u, 17, 0.9), P(u, -5, 0.9)], trim, shade=1.0)
        b.quad([p(-7.5, 2, t), p(7.5, 2, t), p(7.5, 2, t + 3.6), p(-7.5, 2, t + 3.6)], one, shade=1.0)
    elif how == 1:                                                     # a round roof like a wave
        g = np.linspace(0, math.pi, 9)
        for a, e in zip(g, g[1:]):
            f = lambda q, d, o: p(-9.6 * math.cos(q) * o, d, t - 0.4 + 6.4 * math.sin(q) * o)
            b.quad([f(a, -5, 1), f(e, -5, 1), f(e, 17, 1), f(a, 17, 1)], two if int(a * 10) % 2 else trim, shade=1.0)
            b.add([p(0, 1.9, t), f(a, 1.9, 0.92), f(e, 1.9, 0.92)], np.tile(np.array(at_(0, -1, 0)) - at_(0, 0, 0), (3, 1)), [(0, 1, 2)], one, shade=1.0)
    elif how == 2:                                                     # a pointed roof with four sides
        P, tip = [p(-10.5, -4.5, t), p(10.5, -4.5, t), p(10.5, 17.5, t), p(-10.5, 17.5, t)], p(0, 6.5, t + 9)
        for i in range(4):
            q = np.array([P[i], P[(i + 1) % 4], tip])
            b.add(q, np.tile(np.cross(q[1] - q[0], q[2] - q[0]), (3, 1)), [(0, 1, 2)], two, shade=1.0)
        b.quad(P[::-1], trim, shade=0.8)
    else:                                                              # a flat round lid with a look-out
        b.lathe(p(0, 7, t), [(12.4 * s, 0), (13 * s, 0.6 * s), (12.4 * s, 1.4 * s), (0, 1.5 * s)], trim, 20, shade=1.0)
        b.lathe(p(0, 8, t + 1.4), [(4.6 * s, 0), (4.6 * s, 4 * s)], two, 12, shade=1.0)
        b.lathe(p(0, 8, t + 5.4), [(6 * s, 0), (5.8 * s, 0.9 * s), (0, 1.8 * s)], trim, 14, shade=1.0)
    b.bar(p(8.6, 14, t), p(8.6, 14, t + 15), 0.28 * s, WHITE, 5)
    b.quad([p(8.6, 14, t + 14.6), p(8.6, 14, t + 10), p(15.4, 12.6, t + 10.6), p(15.4, 12.6, t + 14.8)], RED, shade=1.0)
    for u in (-10.6, 10.6):                                            # rail
        for q in (2.4, 4.8):
            b.bar(p(u, -6.6, z + 1 + q), p(u, 2, z + 1 + q), 0.22 * s, trim, 4)
        b.bar(p(u, -6.6, z), p(u, -6.6, z + 6), 0.3 * s, trim, 4)
    for a, e in ((-10.6, -3.4), (3.4, 10.6)):
        for q in (2.4, 4.8):
            b.bar(p(a, -6.6, z + 1 + q), p(e, -6.6, z + 1 + q), 0.22 * s, trim, 4)
    b.quad([p(-3.2, -19, 0.1), p(3.2, -19, 0.1), p(3.2, -7, z + 1), p(-3.2, -7, z + 1)], WOOD, pattern=3)          # the ramp
    for e in (-1, 1):
        b.bar(p(e * 3.3, -19, 0.1), p(e * 3.3, -7, z + 0.8), 0.35 * s, trim, 4)
        b.bar(p(e * 3.3, -18, 3.4), p(e * 3.3, -7, z + 5.6), 0.22 * s, trim, 4)
    a = np.linspace(0, 2 * math.pi, 13)
    for i in range(12):
        f = lambda q: p(-7.2 + 1.5 * math.cos(q), -7.0, z + 3.8 + 1.5 * math.sin(q))
        b.bar(f(a[i]), f(a[i + 1]), 0.48 * s, WHITE if i // 2 % 2 else RED, 5)
    figure(b, *p(5.6, -3.6, z + 1.1), turn, "stand", RED, 5.0 * s)


def yacht(b, p, turn, long, stripe=NAVY, decks=3, fine=1, hull=WHITE):
    """A white motor yacht with sharp lines"""
    h = B.Here(b, p, turn)
    x = np.linspace(-1, 1, 11 if fine else 7)
    half = long * 0.135 * np.where(x < 0.1, 1 - 0.10 * np.abs(x) ** 2, np.maximum(1 - np.clip((x - 0.1) / 0.9, 0, 1) ** 2.2, 0.0)) + 0.01
    deck = long * (0.075 + 0.055 * np.clip(x + 0.2, 0, 2) ** 1.4)
    f = lambda u, v, z: tuple(h(u, v, z))
    for e in (-1, 1):
        S = [[f(x[i] * long / 2 * k + (0.06 * long * max(x[i], 0) * o), e * half[i] * w, z(i)) for i in range(len(x))] for k, w, z, o in ((0.93, 0.72, lambda i: -long * 0.02, 0), (0.97, 0.90, lambda i: long * 0.018, 0.4), (0.98, 0.93, lambda i: long * 0.030, 0.5), (1.0, 1.0, lambda i: deck[i], 1.0))]
        col = np.array([[stripe] * len(x), [stripe] * len(x), [hull] * len(x), [hull] * len(x)], float)
        B.sheet(b, S, col, away=h(0, 0, long * 0.05), sharp=True, rough=0.2, coat=0.8, shade=1.0)
    for i in range(len(x) - 1):
        b.quad([f(x[i] * long / 2 + 0.06 * long * max(x[i], 0), -half[i], deck[i]), f(x[i + 1] * long / 2 + 0.06 * long * max(x[i + 1], 0), -half[i + 1], deck[i + 1]), f(x[i + 1] * long / 2 + 0.06 * long * max(x[i + 1], 0), half[i + 1], deck[i + 1]), f(x[i] * long / 2 + 0.06 * long * max(x[i], 0), half[i], deck[i])], (0.55, 0.38, 0.22), shade=1.0)
    b.quad([f(-long / 2, half[0], -1), f(-long / 2, -half[0], -1), f(-long / 2, -half[0], deck[0]), f(-long / 2, half[0], deck[0])], hull, rough=0.3)
    z, w = long * 0.075, half.max()
    for i in range(decks):
        a, e, q, t = -0.34 + 0.05 * i, 0.26 - 0.13 * i, w * (0.80 - 0.13 * i), long * 0.062
        nose = 0.07 * long
        Q = np.array([(a * long, -q), (e * long, -q), (e * long + nose, -q * 0.45), (e * long + nose, q * 0.45), (e * long, q), (a * long, q)])
        up = Q - np.array([(0, 0), (nose * 0.9, 0), (nose * 1.1, 0), (nose * 1.1, 0), (nose * 0.9, 0), (0, 0)])
        mid = lambda k: Q + (up - Q) * k
        prism(b, f, mid(0), z, z + t * 0.35, WHITE, to=mid(0.35), rough=0.3, shade=1.0)
        prism(b, f, mid(0.35) * (0.995, 0.97), z + t * 0.35, z + t * 0.80, (0.025, 0.05, 0.065), to=mid(0.80) * (0.995, 0.97), rough=0.05, coat=1.0, shade=1.0)
        lid = np.array([(a * long - 0.09 * long, -q * 1.04), (e * long, -q * 1.04), (e * long, q * 1.04), (a * long - 0.09 * long, q * 1.04)])
        prism(b, f, lid, z + t * 0.80, z + t, WHITE, rough=0.3, shade=1.0)
        z += t
    for e in (-1, 1):
        b.bar(f(-0.20 * long, e * w * 0.45, z), f(-0.24 * long, e * w * 0.30, z + long * 0.055), long * 0.008, WHITE, 4, shade=1.0)
    b.bar(f(-0.24 * long, -w * 0.34, z + long * 0.055), f(-0.24 * long, w * 0.34, z + long * 0.055), long * 0.010, WHITE, 4, shade=1.0)
    b.ball(f(-0.24 * long, 0, z + long * 0.075), long * 0.018, WHITE, 8, shade=1.0)
    b.bar(f(-0.24 * long, 0, z + long * 0.05), f(-0.27 * long, 0, z + long * 0.15), long * 0.003 + 0.05, WHITE, 3, shade=1.0)
    if fine:                                                           # rail at the bow
        k = [i for i in range(len(x)) if x[i] > 0.15]
        for e in (-1, 1):
            R = [f(x[i] * long / 2 + 0.06 * long * x[i], e * half[i] * 0.94, deck[i] + long * 0.035) for i in k]
            for q, m in zip(R, R[1:]):
                b.bar(q, m, 0.09, STEEL, 3)
            for q in R:
                b.bar(q, np.array(q) - (0, 0, long * 0.035), 0.08, STEEL, 3)


def sail(b, p, turn, s, one=WHITE, two=WHITE, hull=WHITE):
    """A small sailing boat"""
    h = B.Here(b, p, turn)
    f = lambda u, v, z: tuple(h(u * s, v * s, z * s))
    Q = np.array([(-11, -2.4), (0, -3.2), (7, -2.3), (12.5, 0), (7, 2.3), (0, 3.2), (-11, 2.4)])
    prism(b, f, Q * (0.88, 0.7), -1, 2.8, hull, to=Q, lid=WOOD, rough=0.3, shade=1.0)
    prism(b, f, Q * 0.42 - (1, 0), 2.8, 4.4, WHITE, shade=1.0)
    b.bar(f(1, 0, 2), f(1, 0, 34), 0.25 * s, STEEL, 4, shade=1.0)
    b.bar(f(1, 0, 5), f(-9.5, 0, 5), 0.2 * s, STEEL, 4, shade=1.0)
    for foot, tack, high, belly, col in ((0.6, -9.5, 32, 1.5, one), (12, 1.8, 27, 1.8, two)):
        t = np.linspace(0, 1, 5)
        P = [[f((foot + (1 - foot) * a) * (1 - e) + (tack + (1 - tack) * a) * e, belly * math.sin(math.pi * e) * (1 - a), 5.6 + (high - 5.6) * a) for e in np.linspace(0, 1, 4)] for a in t]
        B.sheet(b, P, col, rough=0.8, shade=1.0)


def seaplane(b, p, turn, s, color=ORANGE):
    """A small plane with floats, seen from below on the side"""
    h = B.Here(b, p, turn)
    f = lambda u, v, z: tuple(h(u * s, v * s, z * s))
    a, t = np.linspace(0, 2 * math.pi, 11), np.array(((-10, 0.35, 1.2), (-6, 0.9, 0.6), (-1, 1.7, 0.1), (3, 1.8, 0), (6, 1.3, -0.2), (7.4, 0.5, -0.2)))
    P = [[f(u, r * math.cos(q), z + r * math.sin(q)) for q in a] for u, r, z in t]
    B.sheet(b, P, np.array([[WHITE if math.sin(q) > -0.3 else color for q in a] for _ in t]), away=h(0, 0, 0), sharp=True, rough=0.3, coat=0.6, shade=1.0)
    prism(b, f, np.array([(-0.6, -13), (2.4, -13), (3.0, 0), (2.4, 13), (-0.6, 13), (-1.2, 0)]), 2.0, 2.35, color, rough=0.3, shade=1.0)
    b.quad([f(-0.6, 13, 1.99), f(2.4, 13, 1.99), f(2.4, -13, 1.99), f(-0.6, -13, 1.99)], np.array(WHITE), shade=0.8)
    prism(b, f, np.array([(-10, -4), (-8.4, -4), (-7.6, 0), (-8.4, 4), (-10, 4)]), 1.5, 1.7, color, shade=1.0)
    prism(b, f, np.array([(-10.2, -0.15), (-7.6, -0.15), (-7.6, 0.15), (-10.2, 0.15)]), 1.4, 5.0, color, to=np.array([(-10.6, -0.15), (-9.4, -0.15), (-9.4, 0.15), (-10.6, 0.15)]), shade=1.0)
    b.quad([f(4.2, -1.3, 0.5), f(4.2, 1.3, 0.5), f(2.9, 1.1, 1.95), f(2.9, -1.1, 1.95)], (0.03, 0.06, 0.08), rough=0.05, coat=1.0, shade=1.0)
    for e in (-1, 1):
        prism(b, f, np.array([(-5, e * 3 - 0.5), (4.5, e * 3 - 0.5), (6.4, e * 3), (4.5, e * 3 + 0.5), (-5, e * 3 + 0.5)]), -4.4, -3.3, WHITE, rough=0.3, shade=1.0)
        for u in (-1.5, 2.5):
            b.bar(f(u, e * 1.0, -1), f(u, e * 3, -3.4), 0.16 * s, STEEL, 4)
        b.bar(f(1, e * 1.2, -0.8), f(1, e * 6.5, 2.0), 0.14 * s, STEEL, 4)
    C.disc(b, np.array(f(7.6, 0, -0.2)), np.array(f(1, 0, 0)) - f(0, 0, 0), 2.9 * s, (0.50, 0.52, 0.52), 16, shade=1.0)
    b.ball(f(7.7, 0, -0.2), 0.45 * s, color, 6)


def helicopter(b, p, turn, s, color=TEAL):
    h = B.Here(b, p, turn)
    f = lambda u, v, z: tuple(h(u * s, v * s, z * s))
    B.egg(b, h(0, 0, 0), (h(0, 1.7, 0) - h.p) * s, np.array((0, 0, 1.8 * s)), (h(3.6, 0, 0) - h.p) * s, lambda a, t: np.where((t > 0.25)[..., None], np.array((0.03, 0.07, 0.09)), np.array(color)), 10, 10, sharp=True, rough=0.15, coat=0.8, shade=1.0)
    b.bar(f(-2.6, 0, 0.6), f(-10, 0, 1.2), 0.45 * s, color, 6, shade=1.0)
    prism(b, f, np.array([(-10.8, -0.12), (-9.2, -0.12), (-9.2, 0.12), (-10.8, 0.12)]), 0.4, 3.4, WHITE, shade=1.0)
    b.bar(f(0, 0, 1.6), f(0, 0, 2.7), 0.3 * s, DARK, 5)
    for a in (0.4, 0.4 + math.pi / 2):
        for e in (-1, 1):
            c, n = math.cos(a) * e, math.sin(a) * e
            b.quad([f(-n * 0.25, c * 0.25, 2.7), f(8.5 * c - n * 0.25, 8.5 * n + c * 0.25, 2.8), f(8.5 * c + n * 0.25, 8.5 * n - c * 0.25, 2.8), f(n * 0.25, -c * 0.25, 2.7)], DARK, shade=1.0)
    for e in (-1, 1):
        b.bar(f(-2.4, e * 1.5, -2.6), f(2.8, e * 1.5, -2.6), 0.16 * s, DARK, 4)
        for u in (-1, 1.4):
            b.bar(f(u, e * 0.9, -1.4), f(u, e * 1.5, -2.6), 0.13 * s, DARK, 4)


def bird(b, p, turn, s):
    """A gull that glides"""
    h = B.Here(b, p, turn)
    f = lambda u, v, z: tuple(h(u * s, v * s, z * s))
    b.bar(f(-1.3, 0, 0), f(1.2, 0, 0.1), 0.28 * s, WHITE, 5, shade=1.0)
    for e in (-1, 1):
        for P, c in (([f(0.6, 0, 0.1), f(-0.5, 0, 0.1), f(-0.3, e * 2.2, 0.9), f(0.7, e * 2.2, 0.9)], WHITE), ([f(0.7, e * 2.2, 0.9), f(-0.3, e * 2.2, 0.9), f(-0.7, e * 4.8, 0.5), f(-0.5, e * 4.9, 0.5)], (0.35, 0.37, 0.40))):
            b.quad(P, c, shade=1.0)


def cruise(b, p, turn, L):
    """A great white ship on the horizon"""
    h = B.Here(b, p, turn)
    f = lambda u, v, z: tuple(h(u * L, v * L, z * L))
    Q = np.array([(-0.50, -0.055), (0.30, -0.062), (0.42, -0.04), (0.52, 0), (0.42, 0.04), (0.30, 0.062), (-0.50, 0.055)])
    prism(b, f, Q * (0.95, 0.9), -0.01, 0.012, NAVY, to=Q * (0.955, 0.93), shade=1.0)
    prism(b, f, Q * (0.955, 0.93), 0.012, 0.052, WHITE, to=Q, shade=1.0)
    for i, (a, e, z0, z1) in enumerate(((-0.46, 0.33, 0.052, 0.094), (-0.42, 0.27, 0.094, 0.130), (-0.34, 0.24, 0.130, 0.148))):
        K = outline(a * L, e * L, -0.056 * L, 0.056 * L, (0, 0.03 * L, 0.03 * L, 0), 3)
        shell(b, lambda u, v, z: tuple(h(u, v, z)), K, z0 * L, z1 * L, FAR, WHITE, 3, (0.016 * L, 0.0105 * L), shade=1.0)
        prism(b, lambda u, v, z: tuple(h(u, v, z)), grown(K, 0.004 * L), z1 * L, (z1 + 0.003) * L, WHITE, shade=1.0)
    for u, q in ((-0.22, 1), (-0.13, 0.8)):
        prism(b, f, np.array([(u - 0.03, -0.018), (u + 0.02, -0.018), (u + 0.03, 0), (u + 0.02, 0.018), (u - 0.03, 0.018)]), 0.150, 0.150 + 0.05 * q, CORAL, to=np.array([(u - 0.045, -0.015), (u - 0.005, -0.015), (u + 0.004, 0), (u - 0.005, 0.015), (u - 0.045, 0.015)]), shade=1.0)
    b.bar(f(0.16, 0, 0.148), f(0.15, 0, 0.19), 0.003 * L, WHITE, 4)
    for i in range(12):                                                # lifeboats
        for e in (-1, 1):
            b.box(f(-0.36 + 0.05 * i, e * 0.062, 0.062), (0.03 * L, 0.008 * L, 0.009 * L), ORANGE, turn, shade=1.0)


def lamp(b, x, y, turn, tall=26, color=WHITE):
    """A street lamp: a slim pole and an arm like a wing"""
    c, s = math.cos(turn), math.sin(turn)
    b.lathe((x, y, 0), [(1.1, 0), (0.55, 1.6), (0.32, tall)], color, 6, rough=0.4)
    for e in (-1, 1):
        q = (x + e * c * 5, y + e * s * 5, tall + 1.0)
        b.bar((x, y, tall - 0.6), q, 0.26, color, 4)
        b.box((q[0], q[1], q[2] - 0.35), (3.0, 1.2, 0.5), (1.25, 0.95, 0.55), turn, bottom=True, pattern=255)


def bench(b, x, y, turn, color=TEAL):
    at = C.frame(x, y, turn)
    for d in (-0.9, 0.3):
        slab(b, at, -4.4, 4.4, d - 0.5, d + 0.5, 1.7, 2.0, color, bottom=True)
    slab(b, at, -4.4, 4.4, 1.1, 1.4, 2.6, 4.2, color, bottom=True)
    for u in (-3.6, 3.6):
        slab(b, at, u - 0.2, u + 0.2, -1.2, 1.4, 0, 1.7, WHITE)
        slab(b, at, u - 0.2, u + 0.2, 1.2, 1.5, 1.7, 4.2, WHITE)


def bed(b, at, Q, z, plants=8, wall=WHITE, r=None):
    """A flower bed with a low wall and mixed plants"""
    r = r or b.rng
    prism(b, at, Q, 0, z, wall, lid=(0.10, 0.07, 0.04))
    m = Q.mean(0)
    for i in range(plants):
        q = Q[r.integers(len(Q))]
        u = m + (q - m) * r.uniform(0.1, 0.8)
        k = i % 3
        if k == 0:
            fan_palm(b, at(*u, z), r.uniform(3.5, 6), r, 7)
        elif k == 1:
            flowers(b, at(*u, z), r.uniform(1.5, 2.4), ((0.80, 0.14, 0.07), (0.86, 0.50, 0.05), (0.85, 0.80, 0.70))[r.integers(3)], 5)
        else:
            bush(b, at(*u, z), r.uniform(1.6, 2.6), None, 6)


# ---- the lively street
def motel(b, at, u0, u1, night=False):
    """Two floors around a pool, stairs, a sign on a pole"""
    h = 14.0
    for z in (0, h + 1):
        C.paint(b, [at(u0, 0, z), at(u1, 0, z), at(u1, 0, z + h), at(u0, 0, z + h)], PEACH, (0, round((u1 - u0) / 22)), (0, 1), 60, 32 * MOTEL + 3, ((u1 - u0) / round((u1 - u0) / 22), h))
    slab(b, at, u0, u1, 0.1, 34, 0, 2 * h + 1, PEACH, shade=0.9, bottom=False)
    slab(b, at, u0 - 2, u1 + 2, -9, 36, 2 * h + 1, 2 * h + 3, WHITE, shade=1.0)
    slab(b, at, u0 - 2, u1 + 2, -9.4, -8.6, 2 * h + 0.6, 2 * h + 3.6, TEAL, shade=1.0)
    slab(b, at, u0 - 1, u1 + 1, -8, 0, h, h + 1, WHITE, shade=0.9)
    for u in np.linspace(u0, u1, int((u1 - u0) / 22) + 1):
        b.bar(at(u, -8, 0), at(u, -8, 2 * h + 1), 0.45, WHITE, 5)
    for u in np.arange(u0, u1, 3.6):
        b.bar(at(u, -8, h + 1), at(u, -8, h + 5.4), 0.16, TEAL, 3)
    for q in (3.2, 5.4):
        b.bar(at(u0, -8, h + q), at(u1, -8, h + q), 0.24, TEAL, 4)
    for i in range(9):                                                 # stairs
        slab(b, at, u0 - 3 - 2.4 * (i + 1), u0 - 3 - 2.4 * i, -8, -2, h - 1.6 * i - 0.8, h - 1.6 * i, WHITE)
    b.bar(at(u0 - 2, -8, h + 5), at(u0 - 25, -8, 5), 0.3, TEAL, 4)


def pole_sign(b, x, y, turn, high, one, two, icon=7, s=1.0):
    """A sign on a pole made of simple shapes: a big arrow, a disc, a board"""
    at0 = C.frame(x, y, turn)
    at = lambda u, d, z: at0(u * s, d * s, z)
    for u in (-3.4, 3.4):
        slab(b, at, u - 0.5, u + 0.5, 0, 1, 0, high, WHITE)
    for e in (0, 1):
        q0 = C.frame(*at0(0, 0.5 * s, 0)[:2], turn + math.pi * e)
        q = lambda u, d, z: q0(u * s, d * s, high + z * s)
        slab(b, q, -10, 10, -1.2, 0, -12, -5.2, two, shade=1.0)
        slab(b, q, -9.2, 9.2, -1.4, -1.2, -11.3, -5.9, CREAM, shade=1.0)
        for k in range(4):
            slab(b, q, -7.6 + 4.2 * k, -4.6 + 4.2 * k, -1.7, -1.4, -9.8, -7.4, one if k % 2 else two, shade=1.0)
        C.disc(b, np.array(q(0, -1.5, 3.6)), np.array(q0(0, -1, 0)) - q0(0, 0, 0), 8.6 * s, one, 22, shade=1.0)
        C.disc(b, np.array(q(0, -1.7, 3.6)), np.array(q0(0, -1, 0)) - q0(0, 0, 0), 7.4 * s, CREAM, 22, shade=1.0)
        C.picture(b, q, -4, 4, -0.4, 7.6, 64 + icon, np.array(two), -1.9, shade=1.0)
        for k in range(14):
            a = k * math.pi / 7
            C.disc(b, np.array(q(8.0 * math.cos(a), -1.9, 3.6 + 8.0 * math.sin(a))), np.array(q0(0, -1, 0)) - q0(0, 0, 0), 0.6 * s, (1.5, 1.05, 0.5), 6, pattern=255)
        P = [q(12.5, -1.0, 9), q(8.6, -1.0, 9), q(8.6, -1.0, -1), q(5.6, -1.0, -1), q(10.5, -1.0, -8), q(15.4, -1.0, -1), q(12.5, -1.0, -1)]
        b.add([q(10.5, -1.0, 0)] + P, np.tile(np.array(q0(0, -1, 0)) - q0(0, 0, 0), (8, 1)), [(0, i, i % 7 + 1) for i in range(1, 8)], RED if e == 0 else two, shade=1.0)


def diner(b, at, u0, u1, color=AQUA):
    """A long low house with round ends, chrome bands and big windows"""
    Q = outline(u0, u1, 0, 26, (12, 12, 12, 12), 5)
    prism(b, at, Q, 0, 6, RED, rough=0.3, coat=0.6)
    for z in (1.4, 3.2, 5.0):
        rim(b, at, Q, z, 0.7, 0.25, (0.72, 0.72, 0.70), under=False, rough=0.15, metal=1.0)
    shell(b, at, Q, 6, 13, VILLA, WHITE, 5, (6, 7), shade=0.95)
    rim(b, at, Q, 13, 3.6, 1.6, color, rough=0.4)
    rim(b, at, Q, 14.2, 0.9, 1.9, (0.80, 0.78, 0.72), under=False)
    top(b, at, grown(Q, 1.6), 16.6, (0.62, 0.60, 0.55), shade=1.0)
    m = Q.mean(0)
    prism(b, at, m + (Q - m) * (0.62, 0.55), 16.6, 20, WHITE, shade=1.0)
    c = (u0 + u1) / 2
    slab(b, at, c - 5, c + 5, -4, 0, 0, 14, WHITE)
    b.quad([at(c - 3.4, -4.1, 0.6), at(c + 3.4, -4.1, 0.6), at(c + 3.4, -4.1, 11), at(c - 3.4, -4.1, 11)], (0.10, 0.12, 0.12), rough=0.06, coat=1.0)
    for e in (-1, 1):
        b.bar(at(c + e * 0.7, -4.5, 4), at(c + e * 0.7, -4.5, 8), 0.25, STEEL, 4, metal=1.0, rough=0.2)
    slab(b, at, c - 6.5, c + 6.5, -6.5, 0, 14, 15.4, RED, shade=1.0)
    for i in range(3):
        slab(b, at, c - 1.2 - 1.6 * (i - 1), c - 0.2 - 1.6 * (i - 1), -5, 2, 15.4, 30 - 3.4 * abs(i - 1), (RED, WHITE, RED)[i], shade=1.0)
    C.disc(b, np.array(at(c, -5.6, 26)), np.array(at(0, -1, 0)) - at(0, 0, 0), 5.0, GOLD, 18, shade=1.0)
    C.picture(b, at, c - 3.0, c + 3.0, 23, 29, 64, np.array(RED), -5.9, shade=1.0)


def car_hire(b, at, u0, u1, r):
    """A white roof like a wing over a house of glass, cars in a row before it"""
    Q = outline(u0 + 8, u1 - 20, 6, 30, (3, 10, 3, 3), 4)
    shell(b, at, Q, 0, 13, VILLA, WHITE, 9, (9, 13))
    n = 12
    x = np.linspace(u0, u1, n + 1)
    H = lambda u: 14 + 9 * ((u - u0) / (u1 - u0)) ** 2.2
    for a, e in zip(x, x[1:]):
        b.quad([at(a, -10, H(a) + 1.4), at(e, -10, H(e) + 1.4), at(e, 34, H(e) + 1.4), at(a, 34, H(a) + 1.4)], WHITE, shade=1.0)
        b.quad([at(a, 34, H(a)), at(e, 34, H(e)), at(e, -10, H(e)), at(a, -10, H(a))], np.array(WHITE) * 0.9, shade=0.8)
        b.quad([at(a, -10.1, H(a) - 0.2), at(e, -10.1, H(e) - 0.2), at(e, -10.1, H(e) + 1.8), at(a, -10.1, H(a) + 1.8)], ORANGE, shade=1.0)
    for u in (u0 + 3, u1 - 6):
        for d in (-6, 30):
            b.bar(at(u, d, 0), at(u + (4 if u > u0 + 9 else 0), d, H(u)), 0.55, WHITE, 6)


def mural(b, at, u0, u1, deep, h, color, seed=0):
    """A house with a picture over its whole wall"""
    slab(b, at, u0, u1, 0, deep, 0, h, color, shade=0.95)
    C.paint(b, [at(u0 + 1.5, -0.25, 9), at(u1 - 1.5, -0.25, 9), at(u1 - 1.5, -0.25, h - 3), at(u0 + 1.5, -0.25, h - 3)], WHITE, (0, 1), (0, 1), 60, 32 * MURAL, (20, 20), shade=1.0)
    slab(b, at, u0 - 0.8, u1 + 0.8, -0.8, deep + 0.8, h, h + 1.6, WHITE, shade=1.0)


def villa(b, at, w, r, color, up=9.0):
    """A white house of boxes with much glass, a garden to the water"""
    A = outline(-w / 2, w / 2, 0, w * 0.6, (0,) * 4)
    shell(b, at, A, 0, 11, VILLA, WHITE, r.integers(32), (10, 11))
    slab(b, at, -w / 2 - 3, w / 2 + 4, -5, w * 0.6, 11, 12.6, color, shade=1.0)
    e = 1 if r.random() < 0.5 else -1
    Q = outline(e * w * 0.1 - w * 0.3, e * w * 0.1 + w * 0.3, -2, w * 0.5, (0,) * 4)
    shell(b, at, Q, 12.6, 22, VILLA, color, r.integers(32), (9, 9.4), shade=1.0)
    slab(b, at, e * w * 0.1 - w * 0.34, e * w * 0.1 + w * 0.36, -6, w * 0.52, 22, 23.4, WHITE, shade=1.0)
    for u in (-w * 0.45, w * 0.45):
        bush(b, at(u, -6, 0), 3.4)


# ---- far things
def sea(far):
    """The open water: its waves are made by the light program (pattern 32)"""
    t = np.sinh(np.linspace(-1, 1, 110) * 4.2) / math.sinh(4.2) * 3650
    s = np.concatenate([np.arange(-30, 200, 8.0), np.geomspace(206, 7000, 32)])
    f, d = shore(t)
    n = np.stack([np.ones_like(d), -d], 1) / np.sqrt(1 + d * d)[:, None]
    near = np.exp(-(s[None] / 500) ** 2)[..., None]                       # further out all ways lead straight east
    P = np.stack([f, t], 1)[:, None] + s[None, :, None] * (n[:, None] * near + np.array((1.0, 0)) * (1 - near))
    q = np.linalg.norm(P, axis=2, keepdims=True)
    P = P * np.minimum(1, 3730 / np.maximum(q, 1))
    V = np.concatenate([P, (level(P[..., 0], P[..., 1]) - 0.35)[..., None]], 2)
    a, m = V.shape[:2]
    g = np.arange(a * m).reshape(a, m)[:-1, :-1].ravel()
    N = np.repeat(np.concatenate([n, np.full((a, 1), 0.02)], 1)[:, None], m, 1)
    far.add(V.reshape(-1, 3), N.reshape(-1, 3), np.concatenate([np.stack([g, g + 1, g + m + 1], 1), np.stack([g, g + m + 1, g + m], 1)]), (0.02, 0.4, 0.4), pattern=32, rough=0.1, shade=1.0)
    v = far.v[-1]
    v["pos"][:, 3] = np.round(np.clip(np.tile(s, a) / 4000, -1, 1) * 32767)
    v["light"][:, :3] = far.sky


def causeway(b, far):
    """A white bridge in a long bend over the bay, one slender mast with ropes"""
    p = np.array([(-303, 322), (-303, 620), (-60, 700), (140, 1060)], float)
    t = np.linspace(0, 1, 45)
    way = sum(k[:, None] * q for k, q in zip(((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3), p))
    z = 1.5 + 34 * t ** 0.8 + 30 * np.sin(math.pi * np.clip(t * 1.05, 0, 1)) ** 1.3
    d = np.gradient(way, axis=0)
    d /= np.hypot(*d.T)[:, None]
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    q = lambda i, o, h: (*(way[i] + n[i] * o), z[i] + h)
    for i in range(44):
        far.quad([q(i, -15, 0), q(i, 15, 0), q(i + 1, 15, 0), q(i + 1, -15, 0)][::-1], (0.13, 0.13, 0.14), shade=1.0)
        far.quad([q(i, -9, -5), q(i + 1, -9, -5), q(i + 1, 9, -5), q(i, 9, -5)][::-1], np.array(WHITE) * 0.7, shade=0.7)
        for o in (-1, 1):
            for (o0, h0), (o1, h1) in (((9, -5), (16, -1)), ((16, -1), (16, 3.4)), ((16, 3.4), (15, 3.4)), ((15, 3.4), (15, 0))):
                P = [q(i, o * o0, h0), q(i + 1, o * o0, h0), q(i + 1, o * o1, h1), q(i, o * o1, h1)]
                far.quad(P if o < 0 else P[::-1], WHITE, shade=1.0)
        if i % 3 == 1:
            w = bay(way[i, 1])
            if z[i] - w > 6:
                for o in (-7, 7):
                    c = q(i, o, 0)
                    far.lathe((c[0], c[1], w - 2), [(4.2, 0), (4.2, 3), (2.4, 4.5), (2.4, max(z[i] - w - 6, 5)), (4.6, z[i] - w - 2)], np.array(WHITE) * 0.92, 8, shade=0.95)
        if i % 2 == 0 and i:
            for o in (-1, 1):
                far.bar(q(i, o * 15.5, 3), q(i, o * 15.5, 17), 0.35, WHITE, 3)
                far.bar(q(i, o * 15.5, 17), q(i, o * 10, 18), 0.35, WHITE, 3)
    m = 24
    c, h = np.array(q(m, 0, 0)), 150.0                                 # the mast: two legs that meet
    for o in (-1, 1):
        a = np.array(q(m, o * 19, 0))
        far.bar((a[0], a[1], bay(way[m, 1]) - 2), a, 4.0, WHITE, 8, shade=1.0)
        far.bar(a, c + (0, 0, h * 0.72), 3.4, WHITE, 8, shade=1.0)
        for i in range(1, 9):
            for e in (-1, 1):
                far.bar(q(m + e * (i + 1), o * 15.5, 3), c + (0, 0, h * (0.66 + 0.038 * i)), 0.45, (0.82, 0.80, 0.74), 3, shade=1.0)
    far.bar(c + (0, 0, h * 0.70), c + (0, 0, h), 3.2, WHITE, 8, shade=1.0)
    far.ball(c + (0, 0, h), 4.0, GOLD, 8, shade=1.0)
    for i in range(3, 42, 3):                                          # cars on it
        o, k = (-8, 8)[i % 2], (i // 3) % 9
        far.box(q(i, o, 0.6), (13, 6, 3.0), CARS[k], math.atan2(d[i, 1], d[i, 0]), shade=1.0)
        far.box(q(i, o, 3.6), (6.5, 5, 2.4), DARK, math.atan2(d[i, 1], d[i, 0]), taper=0.8, shade=1.0, rough=0.1)


def skyline(b, far):
    """The city on the other side of the bay and behind the hotels, in three depths; every house has a place of its own"""
    r = far.rng
    x = np.arange(-3300, 700, 110.0)                                   # its shore: a wall, a green, trees
    line = lambda q: 1030 + 45 * math.sin(q * 0.004 + 1) + 0.00005 * (q + 200) ** 2
    for a in x:
        e = a + 110
        w0, w1 = line(a), line(e)
        far.quad([(a, w0, 20), (e, w1, 20), (e, w1, 39), (a, w0, 39)], (0.60, 0.52, 0.40), pattern=3)
        far.quad([(a, w0, 39), (e, w1, 39), (e, 3300, 44), (a, 3300, 44)], (0.16, 0.24, 0.07), pattern=3, shade=1.0)
        for k in range(5):
            px = r.uniform(a, e)
            if k < 2 and -900 < px < 700:
                palm(far, (px, line(px) + r.uniform(8, 30), 38), r.uniform(48, 80), r, 0.36, 0.3)
            else:
                s = r.uniform(12, 24)
                far.ball((px, line(px) + r.uniform(10, 50), 38 + s * 0.4), s, np.array(LEAF[r.integers(4)]) * r.uniform(0.8, 1.2), 7, bumps=0.25, pattern=21, rough=0.9, shade=1.0)
    e = np.array([(700, line(700), 20), (700, 3300, 20), (700, 3300, 44), (700, line(700), 39)])
    far.quad(e, (0.50, 0.42, 0.32))
    hues = [WHITE, (0.56, 0.29, 0.17), (0.80, 0.70, 0.54), (0.24, 0.36, 0.42), (0.62, 0.42, 0.26), WHITE, (0.34, 0.44, 0.44)]
    glass = [(0.05, 0.30, 0.38), (0.09, 0.20, 0.36), (0.16, 0.36, 0.36), (0.30, 0.22, 0.13), (0.04, 0.16, 0.24)]
    hows = ["oval", "spire", "dome", "slope", "bow", "gate", "steps", "plain", "crown", "spire", "steps", "slope", "dome"]
    k = 0
    def one(x_, y_, w, h, base=40.0, turn=None):
        nonlocal k
        g0 = C.frame(x_, y_, math.atan2(-y_, -x_) if turn is None else turn)
        g = lambda u, d, z: g0(u, d, z + base)
        how, dist = hows[k % 13], math.hypot(x_, y_)
        kind = (BALCONY if dist < 1500 else FAR, GLASS, DECO, GLASS, GLASS)[k % 5]        # calm glass, painted walls and white balconies in turn
        col = glass[k // 2 % 5] if kind == GLASS else hues[k % 7]
        c = (max(w / 8, 9), max(dist * 0.0105, 10.5))
        c = (w / 3.6, c[1] * 2.6) if kind == GLASS else (w / 5, c[1] * 1.6) if kind == DECO else c
        tower(far, g, 0, 0, w, w * r.uniform(0.6, 0.9), h, kind, np.array(col) * r.uniform(0.94, 1.05), k * 7 + 3, how, c, 3 if dist < 1700 else 2)
        k += 1
    # first row: at the water, low and high in turn
    for x_, h, w in ((-760, 150, 95), (-640, 235, 78), (-535, 120, 110), (-425, 285, 84), (-318, 170, 92), (-215, 330, 80), (-108, 135, 120), (2, 250, 82), (108, 190, 96), (222, 350, 88), (330, 145, 104), (432, 240, 76), (530, 110, 100), (610, 185, 70)):
        one(x_, line(x_) + r.uniform(85, 120), w, h)
    for x_, h, w in ((-900, 360, 100), (-745, 420, 96), (-590, 330, 110), (-470, 470, 92), (-330, 380, 118), (-170, 545, 104), (-20, 400, 110), (120, 500, 96), (265, 430, 120), (400, 370, 92), (520, 300, 100)):
        one(x_, 1500 + r.uniform(-60, 90), w, h)
    for i, x_ in enumerate(np.linspace(-1500, 640, 15)):
        one(x_ + r.uniform(-30, 30), 2300 + r.uniform(-150, 250), r.uniform(120, 170), (520, 700, 610, 790, 560)[i % 5] * r.uniform(0.92, 1.06))
    # behind the hotels
    for u, d, h in ((-1060, 170, 300), (-1120, 520, 290), (-1010, 690, 220), (-1080, -250, 290), (-1130, -560, 300)):
        one(u, d, r.uniform(90, 120), h, 0)
    for i in range(13):
        a = math.radians(118 + 11 * i)
        q = 1750 + r.uniform(-150, 350)
        one(q * math.cos(a), q * math.sin(a), r.uniform(110, 160), q * (0.13, 0.20, 0.10, 0.23)[i % 4], 20)
    # south: lower, with much green, and hotels along the coast
    for i in range(9):
        a = math.radians(232 + 7.5 * i)
        q = 1250 + r.uniform(-120, 500)
        one(q * math.cos(a), q * math.sin(a), r.uniform(90, 130), q * (0.13, 0.20, 0.10, 0.17)[i % 4], 0)
    for i in range(9):
        y_ = -1060 - 270 * i
        one(250 - 0.03 * abs(y_), y_, 110 + 6 * i, (190, 260, 170, 330, 240)[i % 5] * (1 + 0.10 * i), 0, 0.35)
    for i in range(150):                                               # trees between them
        a, q = math.radians(r.uniform(125, 285)), r.uniform(1000, 1900)
        s = r.uniform(18, 40)
        if q * math.cos(a) < 300:
            far.ball((q * math.cos(a), q * math.sin(a), s * 0.35), s, np.array(LEAF[r.integers(4)]) * r.uniform(0.7, 1.15), 7, bumps=0.25, pattern=21, rough=0.9, shade=1.0)
    t = np.linspace(math.radians(80), math.radians(290), 90)           # a low green rise closes the horizon on land
    high = 95 + 30 * np.sin(5 * t) + 18 * np.sin(13 * t + 1)
    ring = lambda q, h: np.stack([q * np.cos(t), q * np.sin(t), h + 0 * t], 1)
    C.skin(far, [ring(2900, -5), ring(3150, high * 0.7), ring(3500, high)], (0.13, 0.20, 0.10), pattern=22, shade=0.95)


def boulevard(b):
    """The hotels, their pavement, the palms in the middle of the road, cars"""
    r, W = b.rng, C.frame(-372, 0, 0)
    row = [(-338, -262, 4, CREAM, WHITE, "blade", (6, 10), CORAL, 3), (-256, -186, 6, CORAL, WHITE, "tower", (10, 10), TEAL, 6), (-180, -122, 3, AQUA, CREAM, "wave", (12, 5), ORANGE, 7), (-116, -28, 5, YELLOW, WHITE, "round", (6, 20), TEAL, 3),
           (28, 98, 4, MINT, WHITE, "drum", (8, 8), CORAL, 0), (104, 166, 7, WHITE, PEACH, "tower", (8, 8), CORAL, 6), (172, 246, 4, PEACH, WHITE, "wave", (4, 12), NAVY, 3), (252, 330, 5, BLUE, WHITE, "blade", (14, 6), GOLD, 6)]
    for i, (u0, u1, n, col, trim, mid, rr, acc, icon) in enumerate(row):
        hotel(b, W, u0, u1, n, col, trim, 5 * i + (18 if i % 3 == 1 else 2), mid, rr, 56, 13, 10.5 + 0.35 * (i % 3), acc, icon=icon)
    for u, tall, kind in ((-259, 84, 1), (-119, 58, 2), (-25, 96, 1), (101, 66, 3), (249, 90, 1)):      # palms between some of the houses
        palm(b, W(u, -8, 0), tall, r, 0.27, 0.55, kind=kind)
    for s in (-1, 1):                                                  # the kerbs and the green in the middle of the road
        for y0, y1 in ((-242, 26), (44, 320)):
            m, l = (y0 + y1) / 2, y1 - y0
            if s < 0:
                b.box((-346.5, m, 0), (3, l, 0.9), (0.62, 0.55, 0.44), pattern=3)
                b.box((-303.5, m, 0), (7, l - 8, 1.4), (0.66, 0.58, 0.46), top=(0.13, 0.22, 0.05), pattern=3)
            else:
                b.box((-260.8, m, 0), (2.4, l, 0.9), (0.62, 0.55, 0.44), pattern=3)
    for i, y in enumerate(np.arange(-226, 316, 27.0)):
        if abs(y - 35) < 14:
            continue
        if i % 4 == 0:
            palm(b, (-303.5, y, 1), (92, 60, 78, 104, 68, 86)[i // 4 % 6], r, 0.23, 0.6, bow=r.uniform(0.01, 0.06), kind=(1, 3, 1, 1, 0, 3)[i // 4 % 6])
        if i % 2 == 0:
            flowers(b, (-303.5, y + 5, 1.2), 2.2, (0.80, 0.14, 0.07) if i % 4 else (0.86, 0.50, 0.05), 5)
        else:
            lamp(b, -303.5, y, 0, 27)
        bush(b, (-303.5, y + 12, 1.2), 2.6, None, 6, 0.6)
    k = 0
    for y in np.arange(-236, 316, 14.5):                               # parked along the hotels, driving in the middle
        if r.random() < 0.42 and abs(y - 35) > 14:
            auto(b, (-338, y, 0), -math.pi / 2, CARS[k % 9], ("open", "coupe", "cruiser", "suv", "wedge", "open")[k % 6], 0, 1.0, False)
            k += 1
    for x, y, d, kind, col in ((-315, -190, -1, "wedge", ORANGE), (-315, -90, -1, "open", RED), (-331, -20, -1, "van", TEAL), (-315, 96, -1, "coupe", WHITE), (-329, 180, -1, "open", (0.86, 0.50, 0.02)), (-315, 262, -1, "suv", NAVY),
                               (-291, -205, 1, "cruiser", (0.28, 0.58, 0.44)), (-275, -130, 1, "open", (0.02, 0.36, 0.42)), (-291, -52, 1, "wedge", (0.86, 0.50, 0.02)), (-275, 66, 1, "open", WHITE), (-291, 136, 1, "coupe", RED), (-275, 214, 1, "cruiser", CORAL), (-291, 292, 1, "open", NAVY)):
        auto(b, (x, y, 0), math.pi / 2 * d, col, kind, 0, 1.08)
    for y, col in ((-160, CORAL), (120, TEAL)):
        scooter(b, -270, y, math.pi / 2, col)
    for i in range(18):                                                # people on the pavement
        y = r.uniform(-250, 316)
        if abs(y) > 24 or i % 3 == 0:
            figure(b, r.uniform(-352, -348.5) if i % 2 else r.uniform(-258, -252), y, 0, r.choice((-1, 1)) * math.pi / 2 + r.uniform(-0.3, 0.3), ("walk", "stand", "walk", "run", "skate")[i % 5])
    # second row: higher houses behind, white and glass; the street between them leads into the town
    for i, (u, d, w, h, kind, col, how) in enumerate(((-318, 120, 58, 96, BALCONY, PEACH, "steps"), (-222, 132, 50, 138, GLASS, (0.06, 0.28, 0.34), "spire"), (-64, 130, 54, 124, GLASS, (0.05, 0.17, 0.28), "slope"), (64, 124, 52, 92, DECO, (0.52, 0.25, 0.15), "dome"), (212, 122, 58, 112, GLASS, (0.10, 0.24, 0.38), "steps"),
                                                      (-285, 300, 66, 176, BALCONY, WHITE, "crown"), (-140, 320, 60, 128, DECO, (0.26, 0.38, 0.42), "dome"), (142, 300, 62, 192, GLASS, (0.10, 0.34, 0.36), "spire"), (300, 330, 66, 140, GLASS, (0.34, 0.25, 0.13), "gate"),
                                                      (-215, 520, 74, 236, GLASS, (0.28, 0.21, 0.12), "gate"), (76, 500, 72, 214, GLASS, (0.08, 0.26, 0.40), "bow"), (235, 540, 72, 250, BALCONY, WHITE, "gate"))):
        tower(b, W, u, d, w, w * 0.75, h, kind, col, 3 * i + 2, how, (w / 3, max(20, d * 0.055)) if kind == GLASS else (max(11, d * 0.035), max(9.5, d * 0.028)))
    for i in range(40):
        u, d = r.uniform(-330, 330), r.uniform(72, 100)
        if abs(u) > 30:
            bush(b, W(u, d, 0), r.uniform(6, 12), None, 5)
    for i in range(9):
        for e in (-1, 1):
            if i % 2 == 0:
                palm(b, W(e * 25.5, 20 + 48 * i, 0), r.uniform(44, 60), r, 0.34, 0.35)
            if r.random() < 0.7:
                auto(b, W(e * 17, 30 + 48 * i, 0), 0 if e < 0 else math.pi, CARS[(3 * i + e) % 9], ("coupe", "suv", "open")[i % 3], 0, 1.0, False)


def beach(b):
    """Huts of the life guards, sunshades, palms, people, a net, a bar"""
    r, b.sky, b.ground = b.rng, b.sky * 1.30, b.ground * 2.1
    for x, y, one, two, trim, how in ((318, -196, CORAL, CREAM, WHITE, 0), (330, -62, AQUA, WHITE, GOLD, 1), (316, 92, YELLOW, WHITE, TEAL, 3), (334, 224, MINT, CORAL, WHITE, 2), (330, -335, WHITE, BLUE, CORAL, 1), (322, -500, CORAL, WHITE, TEAL, 3)):
        hut(b, x, y, math.pi + r.uniform(-0.35, 0.35), one, two, trim, how, 1.12)
    pairs = [(CORAL, WHITE), (TEAL, WHITE), (GOLD, WHITE), (WHITE, NAVY), (AQUA, CREAM), (ORANGE, CREAM)]
    n = 0
    for y in np.arange(-560, 318, 17.0):
        for x in (292, 350):
            x_, y_ = x + r.uniform(-14, 14), y + r.uniform(-6, 6)
            if r.random() < 0.40 and min(math.hypot(x_ - q, y_ - p) for q, p in ((318, -196), (330, -62), (316, 92), (334, 224), (330, -335), (322, -500), (300, 20), (300, -130))) > 27:
                one, two = pairs[n % 6]
                shade(b, (x_, y_, 0), r.uniform(13, 16), r.uniform(7.5, 9.5), one, two, 8, 0.12)
                a = r.uniform(-0.5, 0.5)
                lounger(b, x_ - 2, y_ - 4.5, math.pi + a, one if n % 2 else two, 0.0, n % 3 == 0)
                if n % 2:
                    lounger(b, x_ - 2, y_ + 4.5, math.pi + a, two, 0.0, n % 5 == 0)
                n += 1
    for y, x, tall in ((-250, 268, 98), (-236, 280, 54), (-150, 266, 44), (-104, 274, 86), (-22, 267, 62), (56, 278, 104), (66, 286, 70), (170, 270, 48), (188, 280, 92), (286, 278, 78), (-300, 282, 74), (-390, 276, 58), (-430, 290, 98), (-540, 280, 72)):      # two together, then a wide gap to the sea
        palm(b, (x, y, -0.5), tall, r, 0.33, 0.7, bow=r.uniform(0.05, 0.26))
        b.ball((x, y, 0), 5, SAND, 10, squash=0.28, pattern=33, id=0)
        if r.random() < 0.6:
            fan_palm(b, (x + 5, y - 4, 0), 7, r, 8)
    for i in range(20):                                                # at the water and on the way
        y = r.uniform(-320, 310)
        x = float(shore(y)[0]) - r.uniform(4, 22) if i % 3 else r.uniform(262, 280)
        figure(b, x, y, 0, r.choice((-1, 1)) * math.pi / 2 + r.uniform(-0.4, 0.4), ("walk", "run", "stand")[i % 3], h=5.2)
    for v in (-16, 16):                                                # a net to play over
        b.bar((300, 20 + v, 0), (300, 20 + v, 13), 0.4, GOLD, 6)
    for z in (8, 12.6):
        b.box((300, 20, z), (0.25, 32, 0.6), WHITE, bottom=True)
    for i in range(1, 16):
        b.bar((300, 4 + 2 * i, 8), (300, 4 + 2 * i, 12.6), 0.06, NAVY, 3)
    for z in (9.3, 10.4, 11.5):
        b.bar((300, 4, z), (300, 36, z), 0.06, NAVY, 3)
    for x, y, how in ((290, 12, "run"), (288, 27, "stand"), (311, 15, "run"), (313, 30, "walk")):
        figure(b, x, y, 0, 0 if x < 300 else math.pi, how, h=5.4)
    b.ball((302, 18, 16), 1.0, WHITE, 8)
    at = C.frame(292, -132, math.pi)                                   # a round bar with a roof of dry leaves
    c = at(0, 8, 0)
    b.lathe(c, [(10, 0), (10, 6.0), (10.8, 6.0), (10.8, 6.8), (0, 6.9)], AQUA, 14)
    for i in range(7):
        a = i * math.tau / 7
        b.bar((c[0] + 8 * math.cos(a), c[1] + 8 * math.sin(a), 0), (c[0] + 8 * math.cos(a), c[1] + 8 * math.sin(a), 17), 0.5, WOOD, 5)
        b.cylinder((c[0] + 13.5 * math.cos(a), c[1] + 13.5 * math.sin(a), 0), 1.1, 4, CORAL, 8)
    b.lathe((c[0], c[1], 15), [(16, 0), (9, 6), (0, 13)], B.STRAW, 16, smooth=False, pattern=33, id=1, shade=1.0)
    b.lathe((c[0], c[1], 25), [(6, 0), (0, 5)], np.array(B.STRAW) * 1.15, 12, pattern=33, id=1, shade=1.0)
    for i in range(3):
        figure(b, c[0] - 13 + 2 * i, c[1] - 9 + 8 * i, 2.8 if i % 2 else 0, 0, "sit" if i % 2 else "stand")


def marina(b, far):
    """The quay with its boards and palms, landing stages, white yachts"""
    r = b.rng
    for x in np.arange(-3600, 420, 335.0):
        for y0, y1 in ((324, 660), (660, 1100)):
            far.quad([(x, y0, bay(y0)), (x + 335, y0, bay(y0)), (x + 335, y1, bay(y1)), (x, y1, bay(y1))], (0.02, 0.18, 0.22), pattern=41, id=14, shade=1.0)
    for x in np.arange(-990, 330, 30.0):
        if abs(x + 303) > 40:
            b.box((x, 322.5, 0), (30, 3, 1.4), (0.68, 0.60, 0.48), pattern=3)
        if -255 < x < 330:
            for h in (3.6, 5.6):
                b.bar((x - 15, 321, h), (x + 15, 321, h), 0.18, WHITE, 3)
            for k in range(3):
                b.bar((x - 15 + 10 * k, 321, 0), (x - 15 + 10 * k, 321, 5.8), 0.28, WHITE, 3)
    for i, x in enumerate(np.arange(-236, 330, 38.0)):
        if i % 2 == 0:
            palm(b, (x, 306, 0), (88, 46, 70, 58)[i // 2 % 4], r, 0.29, 0.55, bow=0.03)
            b.lathe((x, 306, 0), [(3.0, 0), (3.4, 2.4), (2.8, 2.4), (0, 2.3)], WHITE, 10)
        else:
            lamp(b, x, 308, 0, 22)
        bench(b, x + 17, 303, math.pi * 1.5, (TEAL, CORAL)[i % 2])
    n, hull = 0, [NAVY, TEAL, CORAL, NAVY, GOLD, DARK]
    for x, l in ((-190, 160), (-70, 200), (52, 175), (172, 210), (286, 150)):
        for i in range(int(l / 20)):                                   # boards on posts
            y = 326 + 20 * i
            z = bay(y + 10) + 3.0
            b.box((x, y + 10, z - 0.9), (7, 20.2, 0.9), (0.50, 0.36, 0.22), bottom=True, pattern=3)
            for e in (-1, 1):
                if i % 2 == 0:
                    b.bar((x + e * 3.6, y + 2, z - 5), (x + e * 3.6, y + 2, z + 3), 0.6, (0.30, 0.20, 0.12), 5)
                    b.ball((x + e * 3.6, y + 2, z + 3.1), 0.8, WHITE, 5)
        for i in range(int(l / 46)):
            for e in (-1, 1):
                y = 352 + 46 * i + (8 if e > 0 else 0)
                size = r.uniform(38, 56) * (1 + 0.10 * i)
                if n % 5 == 3:
                    sail(b, (x + e * 26, y, bay(y)), math.pi * (0.5 - 0.5 * e) + math.pi + r.uniform(-0.05, 0.05), 1.7, WHITE, (CORAL, TEAL, GOLD)[n % 3], (WHITE, NAVY)[n % 2])
                else:
                    yacht(b, (x + e * (size / 2 + 8), y, bay(y) + 0.3), math.pi * (0.5 - 0.5 * e), size, hull[n % 6], 2 + (n % 3 > 0), 1 if i < 1 and e < 0 else 0)
                n += 1
        figure(b, x + 1, 340, bay(340) + 3, 1.5, "walk")
    at = C.frame(-128, 326, -math.pi / 2)                              # the house of the harbour: round, with a glass look-out
    Q = outline(-20, 20, -58, -34, (12, 12, 12, 12), 4)
    for i, (dx, dy, s, one) in enumerate(((-420, 560, 3.0, WHITE), (300, 640, 2.6, CORAL), (-120, 830, 3.2, WHITE), (90, 900, 2.8, GOLD), (-560, 760, 3.0, TEAL))):
        sail(far, (dx, dy, bay(dy)), r.uniform(-0.6, 0.6) + math.pi * (i % 2), s, WHITE, one)
    yacht(far, (-250, 900, bay(900)), 0.2, 150, NAVY, 3, 0)
    yacht(far, (380 - 200, 640, bay(640)), 2.9, 110, TEAL, 3, 0)
    for i in range(10):
        figure(b, r.uniform(-250, 250), r.uniform(312, 319) if i % 2 else r.uniform(290, 299), 0, r.choice((0, math.pi)) + r.uniform(-0.4, 0.4), ("walk", "stand", "run", "walk")[i % 4])
    # the green tongue between marina and sea, a small white beacon at its end
    y = np.linspace(318, 1000, 30)
    out, up = np.array((-52, -40, -26, -8, 12, 30, 52, 86)), np.array((-6, 1, 5.5, 9, 8, 4.5, 1.0, -5))
    X = 382 + 10 * np.sin(y * 0.02) + 0.05 * (y - 318)
    slim = np.clip((y - 312) / 60, 0.3, 1)
    P = np.stack([X[:, None] + out[None] * slim[:, None], np.repeat(y[:, None], 8, 1), np.array([[bay(q) * (1 - max(o, 0) / 86) for o in out] for q in y]) + up * slim[:, None]], 2)
    c = np.array([[(0.60, 0.46, 0.28) if abs(o - 6) > 28 else (0.17, 0.27, 0.06) for o in out] for _ in y])
    B.sheet(b, P, c, up=True, shade=1.0, **B.land)
    for i in range(20):
        k = r.integers(2, 30)
        if i % 2:
            palm(b, P[k, 3 + i % 2] + (r.uniform(-9, 9), 0, -2), r.uniform(52, 86), r, 0.36, 0.35)
        else:
            bush(b, P[k, 3] + (r.uniform(-8, 12), 0, 0), r.uniform(5, 10), None, 5)
    for i in range(16):
        B.crag(b, P[r.integers(4, 30), 0 if i % 2 else 6] + (r.uniform(-4, 4), r.uniform(-8, 8), 0), r.uniform(5, 11), r, (0.40, 0.33, 0.25), 0.7, 6, 7)
    x_, y_, z_ = 404, 700, 24
    b.lathe((x_, y_, z_), [(13, -6), (12.6, 4), (8.2, 6), (6.4, 74), (8.8, 76), (8.8, 79)], WHITE, 16, shade=1.0)
    for z in (22, 46):
        b.lathe((x_, y_, z_ + z), [(7.9 - z * 0.026, 0), (7.4 - z * 0.026, 10)], CORAL, 16, shade=1.0)
    b.lathe((x_, y_, z_ + 79), [(5.0, 0), (5.0, 9)], (1.8, 1.3, 0.6), 10, pattern=255)
    b.lathe((x_, y_, z_ + 88), [(7.4, 0), (6.6, 2), (0, 9)], CORAL, 14, shade=1.0)


def street(b):
    """The south side: motel, diner, cars to hire, a painted wall, shops, villas at the canal"""
    r, S = b.rng, C.frame(0, -368, math.pi / 2)
    sky, ground = b.sky, b.ground
    b.sky, b.ground = sky * 1.30, ground * 2.1                         # these fronts look away from the sun; the bright square throws light at them
    motel(b, S, -196, -86)
    pole_sign(b, *S(-218, -10, 0)[:2], math.pi / 2 - 0.25, 52, CORAL, TEAL, 7, 1.15)
    diner(b, S, -78, -36)
    car_hire(b, S, 40, 118, r)
    mural(b, S, 126, 206, 52, 62, CREAM)
    hotel(b, S, 214, 286, 4, CORAL, WHITE, 7, "round", (6, 16), 50, accent=TEAL, icon=3)
    hotel(b, C.frame(-372, -372, math.pi / 4), -30, 30, 5, CREAM, WHITE, 19, "drum", (10, 10), 44, accent=CORAL, terrace=False, icon=0)
    for u0, u1, h, col, k in ((-330, -286, 40, AQUA, 5), (-282, -244, 52, YELLOW, 9)):       # shops with flats above
        shell(b, S, outline(u0, u1, 0, 46, (5, 5, 0, 0)), 13, h, DECO, col, k, (12.5, 10))
        C.shops(b, S, u0, u1, 0, False, 13, 22, k)
        rim(b, S, outline(u0, u1, 0, 46, (5, 5, 0, 0)), h, 3, 1, WHITE)
        top(b, S, outline(u0, u1, 0, 46, (5, 5, 0, 0)), h + 1, CREAM)
        slab(b, S, (u0 + u1) / 2 - 8, (u0 + u1) / 2 + 8, -1, 6, h, h + 9, WHITE, shade=1.0)
        slab(b, S, (u0 + u1) / 2 - 4, (u0 + u1) / 2 + 4, -1.4, 6, h, h + 13, CORAL, shade=1.0)
    for i in range(6):                                                 # to hire: a row of open cars
        auto(b, S(48 + 12 * i, -11, 0), math.pi / 2 + 0.35, CARS[(2 * i + 1) % 9], ("open", "wedge", "open", "cruiser", "coupe", "open")[i], 0, 1.05, False)
    for i in range(5):
        auto(b, S(-184 + 22 * i, -15, 0), math.pi / 2, CARS[(3 * i + 2) % 9], ("cruiser", "suv", "coupe", "van", "open")[i], 0, 1.0, False)
    for i, u in enumerate((-226, -82, -34, 34, 122, 210, 292, -290)):
        palm(b, S(u, -7 + 4 * (i % 2), 0), r.uniform(54, 82), r, 0.32, 0.5)
    for i, u in enumerate(np.arange(-250, 330, 46.0)):
        if abs(u) > 34:
            lamp(b, -u, -258, math.pi / 2, 26)
        if abs(u) > 34:
            bed(b, lambda q, d, z, u=u: (-u - 20 + q, -256 + d, z), outline(-7, 7, -2, 2, (2, 2, 2, 2), 3), 1.6, 5, (0.70, 0.62, 0.50), r)
    for x, y, d, kind, col in ((-190, -314, 1, "open", CORAL), (-90, -330, 1, "cruiser", AQUA), (20, -314, 1, "wedge", WHITE), (130, -330, 1, "suv", ORANGE), (205, -314, 1, "open", NAVY), (180, -292, -1, "coupe", GOLD), (70, -276, -1, "open", RED), (-40, -292, -1, "van", MINT), (-150, -276, -1, "wedge", TEAL), (-235, -292, -1, "open", WHITE)):
        auto(b, (x, y, 0), 0 if d > 0 else math.pi, col, kind, 0, 1.08)
    for i in range(3):
        scooter(b, 100 - 90 * i, -274 - 14 * (i % 2), math.pi, (GOLD, TEAL, CORAL)[i])
    for i in range(16):
        u = r.uniform(-320, 290)
        figure(b, *S(u, r.uniform(-20, -12), 0), r.choice((0, math.pi)) + r.uniform(-0.3, 0.3), ("walk", "stand", "walk", "skate", "run")[i % 5])
    # the second row: flats, then gardens, the canal and the villas behind it
    for i, (u, d, w, h, kind, col, how) in enumerate(((-300, 90, 60, 88, BALCONY, WHITE, "steps"), (-215, 100, 54, 120, BALCONY, PEACH, "bow"), (-130, 84, 62, 74, DECO, MINT, "gate"), (76, 78, 56, 92, BALCONY, WHITE, "oval"), (156, 92, 60, 132, GLASS, (0.14, 0.36, 0.40), "crown"), (244, 88, 58, 100, BALCONY, CREAM, "steps"), (-60, 96, 34, 60, DECO, CORAL, "plain"))):
        tower(b, S, u, d, w, w * 0.7, h, kind, col, 5 * i + 1, how, (11, 10))
    y0, y1 = -560, -640
    z = lambda y: 1 + 12 * np.clip((y0 - y) / 80, 0, 1)
    for x in np.arange(-900, 300, 100.0):
        b.quad([(x, y1, z(y1)), (x + 100, y1, z(y1)), (x + 100, y0, z(y0)), (x, y0, z(y0))], (0.02, 0.18, 0.22), pattern=41, id=14, shade=1.0)
        b.box((x + 50, y0, 0), (100, 3, 3), (0.62, 0.55, 0.44), pattern=3)
        b.quad([(x, -900, 16), (x + 100, -900, 16), (x + 100, y1, 16), (x, y1, 16)], (0.15, 0.25, 0.06), pattern=3, shade=1.0)
        b.quad([(x + 100, y1, 10), (x, y1, 10), (x, y1, 16), (x + 100, y1, 16)], (0.62, 0.55, 0.44))
    for i, x in enumerate((-280, -205, -120, -42, 48, 130, 215)):
        at = C.frame(x, -668, math.pi / 2)
        g = lambda u, d, h, at=at: at(u, d, h + 16)
        villa(b, g, 46, r, (WHITE, PEACH, AQUA, CREAM, WHITE, YELLOW, MINT)[i])
        palm(b, g(27, -10, 0), r.uniform(44, 62), r, 0.36, 0.5)
        yacht(b, (x + 10, -618, float(z(-618))), 0.1, 34, (NAVY, CORAL, TEAL)[i % 3], 2, 0)
    for i in range(26):
        bush(b, (r.uniform(-330, 260), r.uniform(-770, -720), 16), r.uniform(9, 18), None, 5)
    for i in range(6):
        palm(b, (r.uniform(-330, 260), r.uniform(-540, -470), 0), r.uniform(48, 72), r, 0.34, 0.35)
    b.sky, b.ground = sky, ground


def build(night=False):
    b, far = Builder(1000, SKY, GROUND, 21), Builder(4000, SKY, GROUND, 22)
    boulevard(b)
    beach(b)
    b.sky, b.ground = np.array(SKY), np.array(GROUND)
    marina(b, far)
    street(b)
    sea(far)
    causeway(b, far)
    skyline(b, far)
    r = far.rng
    on = lambda x, y, up=2.0: (x, y, max(float(level(x, y)), 0) + up)
    cruise(far, on(2500, 520, 0), 1.75, 760)
    for i, (x, y, long, turn) in enumerate(((760, -130, 90, 1.9), (980, 330, 120, 4.4), (1250, -480, 130, 1.2), (900, -620, 85, 2.0))):
        yacht(far, on(x, y, 0), turn, long, (NAVY, TEAL, DARK, CORAL)[i], 3, 0)
    for i, (x, y, s) in enumerate(((620, 60, 1.7), (840, 170, 2.2), (1150, 90, 2.6), (1500, 300, 3.0), (700, -330, 1.8), (1700, -250, 3.2), (1250, 760, 2.8), (1050, -900, 2.8))):
        sail(far, on(x, y), 1.4 + 3.1 * (i % 2) + r.uniform(-0.4, 0.4), s, WHITE, (CORAL, WHITE, GOLD, TEAL)[i % 4], (WHITE, NAVY)[i % 2])
    for x, y, wide, high in ((3000, -900, 420, 90), (2850, 1500, 480, 110)):
        P = B.island(far, np.array(on(x, y, -6)), r, wide, high, 3)
        for _ in range(7):
            i, j = int(r.integers(9, 13)), int(r.integers(0, 52))
            palm(far, P[i, j] - (0, 0, 3), r.uniform(70, 120), r, 0.4, 0.3)
    seaplane(far, (330.0, 900.0, 262.0), 2.75, 5.2)
    helicopter(far, (-760.0, 620.0, 300.0), 0.6, 4.2)
    for i in range(9):
        a = math.radians((-8, -3, 2, 40, 45, 62, -40, -35, 100)[i])
        q = 520 + 40 * (i % 4)
        bird(far, (q * math.cos(a), q * math.sin(a), 92 + 13 * (i % 3) + 5 * (i % 2)), r.uniform(0, 6.28), 2.6)
    far.sky_ball()
    return dict(near=b.mesh(), far=far.mesh(), light=np.array(SKY), pools=[])