"""A racing platform in orbit: a painted deck with gates of light, bridges to eight docks, and round it a sky full of worlds.

Every side has its own landmark (degrees, 0 = +x, against the clock): 8 the landing pad and behind it the great station, 53 the loop of the tube track, 98 gardens under domes,
143 rockets on their towers, 188 the start gate before the blue planet, 233 floating islands with crystals, 278 the cargo dock with its crane, 323 the big dishes below the ringed giant.
The sky (planets, rings, moon, star clouds) is painted by pattern 42, plates, cells, rock, crystal and signs by pattern 43 (light_programs.py)"""
import math

import numpy as np

from build3d import Builder

WHITE, GREY, DARK, STEEL = (0.70, 0.69, 0.66), (0.30, 0.32, 0.35), (0.045, 0.052, 0.065), (0.42, 0.45, 0.49)
TEAL, BLUE, GOLD, ORANGE, RED = (0.015, 0.30, 0.34), (0.025, 0.12, 0.44), (0.86, 0.50, 0.035), (0.86, 0.25, 0.025), (0.62, 0.045, 0.025)
HULL, ROOMS, CELLS, ROCK, CRYSTAL, STRIPES, VENT, PLUME, ARROWS, FOIL, BLINK = range(11)      # the ids of pattern 43
WARM, COOL = (3.4, 2.5, 1.3), (1.3, 2.7, 3.2)                          # lamps
EDGE = 352.0                                                           # radius of the deck
DOCKS = [8 + 45 * k for k in range(8)]


# ---- shapes with a painted face
def polar(deg, r, z=0.0):
    a = math.radians(deg)
    return np.array((r * math.cos(a), r * math.sin(a), z))


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-9)


def net(b, P, color, id=HULL, smooth=True, vary=0.10, out=None, **k):
    """Plates over a net of places P (rows, columns, 3). Every plate knows its own corners (0 to 1), so the light program can paint seams, windows, cells on it.
    On stripes and arrows u is the way along the columns in cm / 1000. out = a place inside: the faces look away from it"""
    P = np.asarray(P, float)
    m, n = P.shape[0] - 1, P.shape[1] - 1
    pick = lambda A: np.stack([A[:-1, :-1], A[:-1, 1:], A[1:, 1:], A[1:, :-1]], 2).reshape(-1, *A.shape[2:])
    Q = pick(P)
    if smooth:
        N = pick(np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)))
    else:
        F = Q.reshape(-1, 4, 3)
        N = np.repeat(np.cross(F[:, 2] - F[:, 0], F[:, 3] - F[:, 1]), 4, 0)
    if out is not None:
        N = N * np.where(np.sum(N * (Q - np.asarray(out, float)), 1) < 0, -1, 1)[:, None]
    c = color(*np.mgrid[0:m, 0:n]).reshape(-1, 3) if callable(color) else np.tile(np.asarray(color, float), (m * n, 1))
    c = np.repeat(c * (1 + vary * b.rng.uniform(-1, 1, (m * n, 1))), 4, 0)
    g = np.arange(m * n)[:, None] * 4
    b.add(Q, N, np.concatenate([g + (0, 1, 2), g + (0, 2, 3)]), c, pattern=43, id=id, **k)
    a = b.v[-1]
    if id in (STRIPES, ARROWS):
        way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[0], axis=0), axis=1))]) / 1000
        u = pick(np.broadcast_to(np.minimum(way, 1), P.shape[:2]))
    else:
        u = np.tile((0, 1, 1, 0), m * n)
    a["pos"][:, 3] = np.round(u * 32767)
    a["color"][:, 3] = np.tile((0, 0, 255, 255), m * n)


def round_(b, way, radius, color, n=16, id=HULL, squash=1.0, **k):
    """A tube along a way, its radius may change; plates on it"""
    w = np.asarray(way, float)
    r = np.broadcast_to(np.asarray(radius, float), len(w))
    t = np.gradient(w, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
    u = np.cross(t[0], (0, 0, 1.0) if abs(t[0][2]) < 0.9 else (1.0, 0, 0))
    a, P = np.linspace(0, 2 * math.pi, n + 1), []
    for p, q, d in zip(w, r, t):
        u = unit(u - d * np.dot(u, d))
        v = np.cross(d, u)
        P.append(p + q * (np.outer(np.cos(a), u) + squash * np.outer(np.sin(a), v)))
    net(b, P, color, id, **k)


def upright(b, at, outline, color, n=20, id=HULL, turn=0.0, **k):
    """Something round that stands: outline = [(radius, height), ...]"""
    q, a = np.asarray(outline, float), np.linspace(0, 2 * math.pi, n + 1) + turn
    P = np.stack([np.outer(q[:, 0], np.cos(a)), np.outer(q[:, 0], np.sin(a)), np.repeat(q[:, 1:2], n + 1, 1)], 2) + np.asarray(at, float)
    net(b, P, color, id, **k)


def crate(b, at, size, color, turn=0.0, cell=12.0, id=HULL, side=None, top=None, axes=None, **k):
    """A box of plates; at = middle of its bottom. side: another id for its long sides. axes: three directions instead of a turn"""
    c, s = math.cos(turn), math.sin(turn)
    X, Y, Z = axes if axes is not None else (np.array((c, s, 0.0)), np.array((-s, c, 0.0)), np.array((0, 0, 1.0)))
    x, y, z = np.array(size, float) / (2, 2, 1)
    at = np.asarray(at, float)
    mid = at + Z * z / 2
    steps = lambda d: np.linspace(0, 1, max(int(round(d / cell)), 1) + 1)
    def face(o, U, V, lu, lv, i, col):
        su, sv = steps(lu), steps(lv)
        net(b, o + U * (su[None, :, None] - 0.5) * lu + V * (sv[:, None, None]) * lv, col, i, smooth=False, out=mid, **k)
    for f in (-1, 1):
        face(at + f * Y * y, X, Z, 2 * x, z, id if side is None else side, color)
        face(at + f * X * x, Y, Z, 2 * y, z, id, color)
    face(at + Z * z - Y * y, X, Y, 2 * x, 2 * y, id if side not in (STRIPES, ARROWS) else HULL, color if top is None else top)
    if at[2] > 25:                                                     # below nobody sees it
        face(at - Y * y, X, Y, 2 * x, 2 * y, HULL, np.array(color) * 0.7)


def lamp(b, at, r, color=WARM, n=8):
    b.ball(at, r, color, n, pattern=255)


def lattice(b, p, q, wide, r, color, step, up=None):
    """A mast or arm of thin bars from p to q"""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = unit(q - p)
    u = unit(np.cross(d, (0, 0, 1.0) if abs(d[2]) < 0.9 else (1.0, 0, 0)))
    v = np.cross(d, u)
    m = max(int(np.linalg.norm(q - p) / step), 1)
    C = [(u * i + v * j) * wide / 2 for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    for c in C:
        b.bar(p + c, q + c, r, color, 4, rough=0.45)
    for i in range(m):
        a, e = p + (q - p) * i / m, p + (q - p) * (i + 1) / m
        for j in range(4):
            b.bar(a + C[j], a + C[(j + 1) % 4], r * 0.7, color, 3, rough=0.45)
            b.bar(a + C[(j + i) % 4], e + C[(j + i + 1) % 4], r * 0.6, color, 3, rough=0.45)


# ---- noise and stone
def bumps(p, seed):
    """Smooth noise in space (-1 to 1) at places p (n, 3)"""
    r = np.random.default_rng(seed)
    T = r.uniform(-1, 1, 512)
    h = lambda q: T[(q[:, 0] * 73 + q[:, 1] * 179 + q[:, 2] * 283 + (q[:, 0] * q[:, 1]) % 7 * 31) % 512]
    i = np.floor(p).astype(int)
    f = p - i
    f = f * f * (3 - 2 * f)
    s = 0
    for d in np.ndindex(2, 2, 2):
        s = s + h(i + d) * np.prod(np.where(np.array(d) == 1, f, 1 - f), 1)
    return s


def stone(b, at, r, color, n=16, seed=0, form=(1, 1, 1), rough_=0.42, island=False, turn=0.0, craters=0):
    """A rock with hollows. island: flat above, hanging tips below"""
    lat, lon = np.linspace(-math.pi / 2, math.pi / 2, n // 2 + 1), np.linspace(0, 2 * math.pi, n + 1)
    D = np.stack([np.outer(np.cos(lat), np.cos(lon)), np.outer(np.cos(lat), np.sin(lon)), np.repeat(np.sin(lat)[:, None], n + 1, 1)], 2)
    d = D.reshape(-1, 3)
    w = bumps(d * 1.4 + 20, seed) + 0.5 * bumps(d * 3.1 + 40, seed + 1) + (0.27 * bumps(d * 6.5 + 60, seed + 2) if n > 14 else 0)
    R = 1 + rough_ * w
    rng = np.random.default_rng(seed + 5)
    for _ in range(craters):
        q = 1 - d @ unit(rng.normal(size=3))
        s = rng.uniform(0.03, 0.14)
        R = R - 0.22 * math.sqrt(s) * np.clip(1 - q / s, 0, 1) ** 0.6 + 0.05 * np.exp(-((q - s) / (0.25 * s)) ** 2)
    P = d * R[:, None]
    if island:
        z, away = P[:, 2], np.hypot(P[:, 0], P[:, 1])
        tips = np.clip(1.10 - away, 0, 1) * (0.75 + 1.1 * np.abs(bumps(P * (2.3, 2.3, 0) + 9, seed + 3)) + 0.5 * bumps(P * (6, 6, 0) + 3, seed + 6))
        P[:, :2] *= (1 + 0.16 * np.sin(np.clip(-d[:, 2], 0, 1) * 9 + 3 * w))[:, None]
        z = np.where(z > 0, 0.13 * z / (np.abs(z) + 0.3) + 0.05 * bumps(P * (3, 3, 0) + 5, seed + 4), z * 0.35 - tips * np.clip(-d[:, 2] * 2.5, 0, 1))
        P = np.stack([P[:, 0], P[:, 1], z], 1)
    P = P.reshape(D.shape) * np.asarray(form, float)
    c, s = math.cos(turn), math.sin(turn)
    P = np.stack([c * P[..., 0] - s * P[..., 1], s * P[..., 0] + c * P[..., 1], P[..., 2]], 2)
    N = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    N[:, 0] = N[:, -1] = N[:, 0] + N[:, -1]
    N[0], N[-1] = (0, 0, -1), (0, 0, 1)
    g = np.arange((n // 2) * (n + 1)).reshape(n // 2, n + 1)[:, :-1].ravel()
    hollow = np.clip(0.80 + 0.45 * w, 0.35, 1.15)
    if island:
        hollow = np.clip(hollow, 0.6, 1.1)
    b.add(np.asarray(at, float) + P.reshape(-1, 3) * r, N.reshape(-1, 3), np.concatenate([np.stack([g, g + 1, g + n + 2], 1), np.stack([g, g + n + 2, g + n + 1], 1)]), np.asarray(color, float) * hollow[:, None], pattern=43, id=ROCK, rough=0.93, shade=np.clip(hollow, 0, 1))


def crystal(b, at, h, r, way, color, n=6):
    """A crystal with six sides that glows from inside"""
    d = unit(way)
    u = unit(np.cross(d, (0.3, 0.9, 0.1)))
    v, a = np.cross(d, u), np.linspace(0, 2 * math.pi, n + 1) + b.rng.uniform(0, 1)
    ring = lambda q, z: np.asarray(at, float) + d * z + q * (np.outer(np.cos(a), u) + np.outer(np.sin(a), v))
    net(b, [ring(r * 0.75, -h * 0.05), ring(r, h * 0.62), ring(0.01, h)], color, CRYSTAL, smooth=False, vary=0.25, rough=0.12)


def cluster(b, at, size, color, count=7):
    for i in range(count):
        a, q = b.rng.uniform(0, 2 * math.pi), (0 if i == 0 else b.rng.uniform(0.15, 0.5))
        way = (q * 1.3 * math.cos(a), q * 1.3 * math.sin(a), 1)
        crystal(b, np.asarray(at, float) + (size * 0.55 * q * math.cos(a), size * 0.55 * q * math.sin(a), 0), size * (1.0 if i == 0 else b.rng.uniform(0.35, 0.75)), size * b.rng.uniform(0.10, 0.16), way, color)


# ---- things
def dish(b, at, r, look, color=WHITE, n=24, rings=5):
    """A dish on its mast; look = where it points"""
    at, d = np.asarray(at, float), unit(look)
    u = unit(np.cross(d, (0, 0, 1.0)))
    v, a, q = np.cross(d, u), np.linspace(0, 2 * math.pi, n + 1), np.linspace(0.06, 1, rings + 1)
    bowl = lambda lift: np.array([at + d * (0.42 * r * t * t + lift) + r * t * (np.outer(np.cos(a), u) + np.outer(np.sin(a), v)) for t in q])
    net(b, bowl(0), color, HULL, rough=0.4, shade=0.95)
    net(b, bowl(-0.05 * r), np.array(color) * 0.6, HULL, rough=0.5)
    net(b, [bowl(0)[-1], bowl(-0.05 * r)[-1]], ORANGE, HULL, vary=0, rough=0.4)
    f = at + d * r * 0.95
    for k in range(3):
        c = 2.1 * k + 0.5
        b.bar(at + d * 0.42 * r + r * 0.98 * (math.cos(c) * u + math.sin(c) * v), f, r * 0.016, STEEL, 4)
    b.ball(f, r * 0.075, GOLD, 10, rough=0.3)
    lamp(b, f + d * r * 0.09, r * 0.03, (3.5, 0.6, 0.2), 6)
    b.ball(at - d * r * 0.12, r * 0.17, GREY, 10, rough=0.4)


def shuttle(b, at, way, size, paint=ORANGE, fire=1.0, up=(0, 0, 1.0), pale=WHITE):
    """A little ship: body, wings, cabin, two engines, their fire"""
    d = unit(way)
    y = unit(np.cross(up, d))
    z = np.cross(d, y)
    at = np.asarray(at, float)
    p = lambda i, j, k: at + size * (d * i + y * j + z * k)
    x = np.array([-1.0, -0.86, -0.3, 0.25, 0.62, 0.85, 1.0])
    w, h = np.array([0.20, 0.25, 0.27, 0.25, 0.18, 0.09, 0.01]), np.array([0.17, 0.21, 0.23, 0.20, 0.13, 0.06, 0.01])
    a = np.linspace(0, 2 * math.pi, 17)
    e = lambda t: np.sign(t) * np.abs(t) ** 0.75
    P = [[p(i, j * e(math.cos(t)), k * e(math.sin(t)) + (0.03 if k > 0.1 else 0)) for t in a] for i, j, k in zip(x, w, h)]
    net(b, P, lambda i, j: np.where(((i == 1) | (j // 4 == 3) & (i > 3))[..., None], np.array(paint), np.array(pale)), HULL, vary=0.05, rough=0.35, out=at, shade=0.95)
    for f in (-1, 1):
        for lift, c in ((0, paint), (-0.05, DARK)):
            net(b, [[p(0.30, f * 0.2, lift), p(-0.80, f * 0.2, lift)], [p(-0.45, f * 0.62, lift), p(-0.86, f * 0.62, lift)], [p(-0.66, f * 0.92, lift + 0.03), p(-0.92, f * 0.92, lift + 0.03)]], lambda i, j: np.where((i == 1)[..., None], np.array(pale), np.array(c)), HULL, vary=0.04, rough=0.35, shade=0.9)
        net(b, [[p(-0.55, f * 0.90, 0), p(-0.98, f * 0.90, 0)], [p(-0.84, f * 0.98, 0.34), p(-1.05, f * 0.98, 0.34)]], paint, HULL, vary=0.02, rough=0.35, shade=1.0)
        round_(b, [p(-0.55, f * 0.27, 0.12), p(-0.9, f * 0.27, 0.12), p(-1.10, f * 0.27, 0.12)], [0.085 * size, 0.12 * size, 0.09 * size], GREY, 10, rough=0.35, out=p(-0.8, f * 0.27, 0.12))
        if fire:
            round_(b, [p(-1.08, f * 0.27, 0.12), p(-1.25, f * 0.27, 0.12), p(-1.12 - 0.85 * fire, f * 0.27, 0.12)], [0.085 * size, 0.075 * size, 0.004 * size], (0.35, 0.75, 1.0), 8, PLUME, vary=0)
            lamp(b, p(-1.11, f * 0.27, 0.12), 0.075 * size, (3.0, 5.0, 6.0), 8)
    q = [[p(i, j * math.cos(t), k + 0.09 * math.sin(t)) for t in np.linspace(0, math.pi, 7)] for i, j, k in ((0.28, 0.13, 0.19), (0.42, 0.15, 0.17), (0.68, 0.09, 0.09), (0.76, 0.02, 0.06))]
    b_ = np.array(q)
    for i in range(3):
        for j in range(6):
            b.quad([b_[i, j], b_[i, j + 1], b_[i + 1, j + 1], b_[i + 1, j]], (0.015, 0.05, 0.08), rough=0.06, coat=1.0, shade=0.9)


def satellite(b, at, size, turn, tilt=0.3):
    """Its cells look to the middle of the deck, turned a little; tilt = how much it leans"""
    at = np.asarray(at, float)
    z = unit(-at * (1, 1, 0.6) + np.cross(at, (0, 0, 1)) * turn)
    d = unit(np.cross((math.sin(tilt) * z[1], -math.sin(tilt) * z[0], math.cos(tilt)), z))
    y = np.cross(z, d)
    crate(b, at - z * size * 0.16, (size * 0.34, size * 0.28, size * 0.34), GOLD, axes=(d, y, z), cell=size * 0.18, id=FOIL, rough=0.25, metal=0.6, shade=1.0)
    for f in (-1, 1):
        b.bar(at + d * f * size * 0.17, at + d * f * size * 0.32, size * 0.015, STEEL, 5)
        net(b, [[at + d * f * size * (0.32 + 0.23 * i) + y * size * 0.16 * j for i in range(4)] for j in (-1, 1)], BLUE, CELLS, vary=0.05, rough=0.2, shade=1.0)
    dish(b, at + y * size * 0.2, size * 0.17, y + (0, 0, 0.2), n=14, rings=2)
    lamp(b, at + z * size * 0.23, size * 0.02, (4, 0.8, 0.2), 6)


def rocket(b, at, h, paint, second, boosters=True):
    """h = its height"""
    x, y, z = at
    r = h * 0.085
    q = [(0.75, 0.05), (1, 0.09), (1, 0.22), (1, 0.34), (1, 0.46), (1, 0.58), (0.98, 0.68), (0.80, 0.80), (0.50, 0.91), (0.2, 0.975), (0.01, 1.0)]
    look = [second, WHITE, WHITE, paint, WHITE, WHITE, second, paint, paint, paint]
    upright(b, at, [(a * r, c * h) for a, c in q], lambda i, j: np.array(look)[i], 20, vary=0.05, rough=0.3)
    a0 = math.atan2(-y, -x)
    for k in range(5):
        a = a0 + (k - 2) * 0.42
        d = np.array((math.cos(a), math.sin(a), 0))
        b.ball(np.array((x, y, z + h * 0.63)) + d * r * 0.95, r * 0.17, (1.5, 1.05, 0.5), 8, pattern=255)
    for k in range(4):
        a = a0 + k * math.pi / 2 + math.pi / 4
        d = np.array((math.cos(a), math.sin(a), 0))
        p = np.array((x, y, z), float)
        for e in (-1, 1):
            o = np.array((-d[1], d[0], 0)) * e * r * 0.05
            net(b, np.array([[p + d * r * 0.95 + (0, 0, h * 0.10), p + d * r * 0.95 + (0, 0, h * 0.30)], [p + d * r * 2.2 + (0, 0, h * 0.015), p + d * r * 2.0 + (0, 0, h * 0.13)]]) + o, paint, rough=0.3, vary=0.02)
        if boosters:
            p = p + np.array((-d[1], d[0], 0)) * 0 + np.array((math.cos(a + math.pi / 4), math.sin(a + math.pi / 4), 0)) * r * 1.5
            upright(b, p, [(0.36 * r, h * 0.03), (0.5 * r, h * 0.06), (0.5 * r, h * 0.2), (0.5 * r, h * 0.36), (0.25 * r, h * 0.44), (0.01, h * 0.47)], lambda i, j: np.array([DARK, WHITE, second, WHITE, paint])[i], 12, vary=0.04, rough=0.3)
    upright(b, at, [(0.85 * r, 0), (0.45 * r, 0.055 * h)], DARK, 14, rough=0.4, metal=0.5)


def tower(b, at, h, turn, color=RED):
    """What holds a rocket: a mast of bars with floors, arms and a crane"""
    x, y, z = at
    d = np.array((math.cos(turn), math.sin(turn), 0))
    w = h * 0.12
    lattice(b, (x, y, z), (x, y, z + h * 1.05), w, h * 0.0075, color, h * 0.105)
    for k in range(1, 10):
        crate(b, (x, y, z + k * h * 0.105), (w * 1.25, w * 1.25, h * 0.008), STEEL, turn, w, rough=0.5)
        lamp(b, np.array((x, y, z + k * h * 0.105 + h * 0.03)) + d * w * 0.62, h * 0.007, WARM, 6)
    crate(b, (x, y, z), (w * 0.35, w * 0.35, h * 1.03), GREY, turn, h * 0.1, rough=0.5)
    for q, c in ((0.36, GOLD), (0.62, WHITE), (0.82, GOLD)):
        crate(b, np.array((x, y, z + h * q)) + d * w * 1.05, (w * 1.3, w * 0.35, h * 0.03), c, turn, w * 0.6, side=STRIPES if c == GOLD else HULL, rough=0.5)
    top = np.array((x, y, z + h * 1.07))
    lattice(b, top - d * w * 1.6, top + d * w * 2.6, w * 0.28, h * 0.004, GOLD, w * 0.4)
    b.bar(top + d * w * 2.3, top + d * w * 2.3 - (0, 0, h * 0.09), h * 0.002, STEEL, 4)
    crate(b, top - d * w * 1.4 - (0, 0, h * 0.03), (w * 0.5, w * 0.4, h * 0.03), DARK, turn, w)
    b.bar(top, top + (0, 0, h * 0.12), h * 0.004, STEEL, 4)
    b.ball(top + (0, 0, h * 0.125), h * 0.011, (5, 0.5, 0.15), 8, pattern=43, id=BLINK)


def dock(b, deg, r, wide, z=0.0, paint=TEAL, second=GOLD, sides=32):
    """A round deck outside with its bridge; gives its middle"""
    m = polar(deg, r, z)
    q = np.array([0.02, 0.22, 0.42, 0.60, 0.76, 0.90, 1.0]) * wide
    a = np.linspace(0, 2 * math.pi, sides + 1)
    P = np.array([m + np.stack([k * np.cos(a), k * np.sin(a), 0 * a], 1) for k in q])
    ringed = lambda i, j: np.where((i == 1)[..., None], np.array(WHITE), np.where((i == 3)[..., None], np.array(paint), np.where(((i + j // 2) % 3 == 0)[..., None], np.array(GREY) * 1.25, np.array(GREY) * 0.85)))
    net(b, P, ringed, HULL, vary=0.12, rough=0.42, shade=0.95)
    s = lambda k, h: np.stack([m[0] + k * np.cos(a), m[1] + k * np.sin(a), 0 * a + m[2] + h], 1)
    net(b, [s(wide, -7), s(wide, 0.6)], GOLD, STRIPES, vary=0, rough=0.5, out=m - (0, 0, 3), shade=0.95)
    net(b, [s(wide, 0.6), s(wide * 0.965, 0.6)], WHITE, HULL, vary=0.03, rough=0.5, shade=1)
    net(b, [s(wide * 0.12, -wide * 0.55), s(wide * 0.45, -wide * 0.38), s(wide * 0.85, -16), s(wide, -7)], GREY, HULL, rough=0.45, out=m)
    for k in range(0, sides, 2):
        p = m + (wide * 0.94 * math.cos(a[k]), wide * 0.94 * math.sin(a[k]), 0)
        b.cylinder(p, 0.9, 1.4, STEEL, 6)
        lamp(b, p + (0, 0, 1.9), 1.15, COOL if k % 4 else WARM, 6)
    d, n = polar(deg, 1), polar(deg + 90, 1)                           # the bridge
    e, f = polar(deg, EDGE - 3, 0), polar(deg, r - wide * 0.97, z)
    t = np.linspace(0, 1, 6)
    s = t * t * (3 - 2 * t)
    W = np.array([e + (f - e) * i + (0, 0, z * (j - i)) for i, j in zip(t, s)])
    net(b, np.stack([W + n * k for k in (-22, -7, 7, 22)]), lambda i, j: np.where((i == 1)[..., None], np.array(paint), np.array(GREY)), HULL, rough=0.45, shade=0.95)
    for k in (-1, 1):
        net(b, [W + n * k * 23 - (0, 0, 7), W + n * k * 23 + (0, 0, 4.5)], WHITE, HULL, rough=0.45, shade=0.95)
        net(b, [W + n * k * 23.1 + (0, 0, 4.5), W + n * k * 21 + (0, 0, 4.5)], second, HULL, rough=0.45, shade=1)
        for i in range(5):
            b.bar(W[i] + n * k * 22.0 + (0, 0, 5), W[i] + (W[i + 1] - W[i]) * 0.7 + n * k * 22.0 + (0, 0, 5), 0.6, WARM, 5, pattern=255)
    return m


def gate(b, deg, r, wide, high, paint, grand=False):
    """An arch of plates with lamps and moving arrows over the way to a dock"""
    d, n, m = polar(deg, 1), polar(deg + 90, 1), polar(deg, r)
    t = np.linspace(0, math.pi, 21)
    e = lambda v: np.sign(v) * np.abs(v) ** 0.55
    way = np.array([m + n * e(math.cos(q)) * wide / 2 + (0, 0, e(math.sin(q)) * high) for q in t])
    out = np.array([n * math.cos(q) + (0, 0, math.sin(q)) for q in t])
    k = high * 0.075
    deep = k * 1.5
    face = lambda s, a, c: [way + out * a - d * s, way + out * c - d * s]
    tint = lambda i, j: np.where(((j // 2) % 2 == 0)[..., None], np.array(paint), np.array(WHITE))
    for s in (deep, -deep):
        net(b, face(s, -k, k), tint, HULL, vary=0.05, rough=0.35, shade=0.95)
    net(b, [way + out * k - d * deep, way + out * k + d * deep], tint, HULL, vary=0.05, rough=0.35, shade=1)
    net(b, [way - out * k - d * deep, way - out * k + d * deep], DARK, HULL, rough=0.4, shade=0.8)
    for i in range(20):
        p = (way[i] + way[i + 1]) / 2 - d * deep * 1.06 + (out[i] + out[i + 1]) / 2 * k * 0.0
        lamp(b, p, k * 0.27, WARM if i % 2 else COOL, 6)
    for s in (-1, 1):
        crate(b, m + n * s * wide / 2 * 1.0, (deep * 2.8, k * 3.6, high * 0.11), DARK, math.radians(deg), 8, side=HULL, rough=0.5)
    sign = high * (0.18 if grand else 0.15)
    a, c = m - n * wide * 0.36 + (0, 0, high * 0.78) - d * deep * 0.7, m + n * wide * 0.36 + (0, 0, high * 0.78) - d * deep * 0.7
    net(b, [np.linspace(a, c, 9), np.linspace(a, c, 9) + (0, 0, sign)], GOLD, ARROWS, vary=0, rough=0.3, shade=1)
    net(b, [np.linspace(a, c, 7) + d * 2, np.linspace(a, c, 7) + d * 2 + (0, 0, sign)], DARK, HULL, rough=0.4)
    for s in (0, 1):
        b.bar(a + (0, 0, s * sign), c + (0, 0, s * sign), k * 0.22, STEEL, 6, rough=0.3)


def glass_tube(b, way, r, lamps=True, ribs=12.0, up=None):
    """A tube for racing: hoops, thin rods that carry the glass, the road inside and its lamps. up: the way to the middle of a loop for every place"""
    w = np.asarray(way, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(w, axis=0), axis=1))])
    m = max(int(s[-1] / ribs), 2)
    at = np.linspace(0, s[-1], m + 1)
    f = lambda A: np.stack([np.interp(at, s, A[:, k]) for k in range(3)], 1)
    W = f(w)
    T = np.gradient(W, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    U = np.tile((0, 0, 1.0), (m + 1, 1)) if up is None else f(np.asarray(up, float))
    U = U - T * np.sum(U * T, 1)[:, None]
    U /= np.linalg.norm(U, axis=1)[:, None] + 1e-9
    S = np.cross(T, U)
    a = np.linspace(0, 2 * math.pi, 15)
    for i in range(m + 1):
        ring = W[i] + r * (np.outer(np.cos(a), S[i]) + np.outer(np.sin(a), U[i]))
        round_(b, ring, r * (0.075 if i % 4 == 0 else 0.038), ORANGE if i % 4 == 0 else WHITE, 4, vary=0, rough=0.35, shade=0.95)
    for q in (0.12, 0.38, 0.62, 0.88, -0.06, 1.06):
        for i in range(m):
            p = lambda j: W[j] + r * (math.cos(q * math.pi) * S[j] + math.sin(q * math.pi) * U[j])
            b.bar(p(i), p(i + 1), r * 0.018, (0.35, 0.55, 0.62), 3, rough=0.1, shade=1)
    low = W - U * r * 0.62
    net(b, np.stack([low + S * r * k for k in (-0.74, -0.45, 0.45, 0.74)]), lambda i, j: np.where((i == 1)[..., None], np.where((j % 2 == 0)[..., None], np.array(BLUE), np.array(TEAL)), np.array(WHITE)), HULL, vary=0.03, rough=0.3, shade=0.95)
    net(b, np.stack([low + S * r * k - U * r * 0.10 for k in (-0.74, 0.74)]), GREY, HULL, rough=0.4, shade=0.8)
    if lamps:
        for i in range(m):
            for k in (-1, 1):
                b.bar(low[i] + k * S[i] * r * 0.76 + U[i] * r * 0.06, low[i] + (low[i + 1] - low[i]) * 0.6 + k * S[i] * r * 0.76 + U[i] * r * 0.06, r * 0.035, COOL if k > 0 else WARM, 4, pattern=255)
    return W, T, U


def pod(b, at, way, up, size, paint):
    """A racing pod in the tube"""
    shuttle(b, np.asarray(at) - np.asarray(up) * size * 0.2, way, size, paint, 0.5, up)


def dome(b, at, r, seed):
    """A garden under a dome of bars"""
    m, rng = np.asarray(at, float), np.random.default_rng(seed)
    upright(b, m, [(r * 1.08, 0), (r * 1.08, r * 0.10), (r * 1.0, r * 0.16)], lambda i, j: np.where((i == 0)[..., None], np.array(WHITE), np.array(TEAL)), 28, vary=0.05, rough=0.4)
    for k in range(14):
        a = k * math.pi / 7
        lamp(b, m + (r * 1.10 * math.cos(a), r * 1.10 * math.sin(a), r * 0.06), r * 0.022, WARM, 6)
    b.lathe(m + (0, 0, r * 0.13), [(r * 0.98, 0), (r * 0.7, r * 0.05), (r * 0.35, r * 0.11), (0.1, r * 0.13)], (0.07, 0.16, 0.025), 20, pattern=21, rough=0.95)
    for k in range(15):                                                # trees and bushes
        a, q = rng.uniform(0, 6.28), r * math.sqrt(rng.uniform(0.02, 0.62))
        p, h = m + (q * math.cos(a), q * math.sin(a), r * 0.18), r * rng.uniform(0.28, 0.60) * (1.1 - 0.5 * q / r)
        if k % 3 == 2:
            for e in range(3):
                b.cone(p + (0, 0, h * (0.12 + 0.24 * e)), h * (0.27 - 0.06 * e), h * 0.42, np.array((0.035, 0.15, 0.05)) * (0.9 + 0.2 * e), 9, pattern=21, rough=0.9, shade=0.95)
        else:
            b.cylinder(p, h * 0.05, h * 0.55, (0.14, 0.085, 0.045), 6)
            for e in range(3):
                b.ball(p + (0, 0, h * 0.72) + rng.normal(size=3) * h * 0.13, h * rng.uniform(0.19, 0.27), np.array((0.10, 0.27, 0.04) if k % 2 else (0.20, 0.30, 0.03)) * rng.uniform(0.85, 1.25), 10, bumps=0.2, pattern=21, rough=0.9, shade=0.95)
    for k in range(26):
        a, q = rng.uniform(0, 6.28), r * math.sqrt(rng.uniform(0.3, 0.9))
        b.ball(m + (q * math.cos(a), q * math.sin(a), r * 0.19), r * 0.045, (GOLD, RED, WHITE)[k % 3], 6, rough=0.8, shade=1)
    lat, n = np.radians((0, 24, 48, 70)), 14                           # the bars of the dome: triangles
    o = m + (0, 0, r * 0.14)
    node = lambda i, j: o + r * np.array((math.cos(lat[i]) * math.cos((j + 0.5 * i) * 2 * math.pi / n), math.cos(lat[i]) * math.sin((j + 0.5 * i) * 2 * math.pi / n), math.sin(lat[i])))
    for i in range(4):
        for j in range(n):
            k = dict(rough=0.25, shade=1.0)
            b.bar(node(i, j), node(i, j + 1), r * 0.012, WHITE, 5, **k)
            if i < 3:
                b.bar(node(i, j), node(i + 1, j), r * 0.010, WHITE, 4, **k)
                b.bar(node(i, j + 1), node(i + 1, j), r * 0.010, WHITE, 4, **k)
            elif j % 2 == 0:
                b.bar(node(3, j), o + (0, 0, r), r * 0.010, WHITE, 4, **k)
    lamp(b, o + (0, 0, r * 1.03), r * 0.035, WARM, 8)


def crew(b, x, y, z, turn, suit, up=False, h=9.0):
    """Somebody in a space suit who watches the race"""
    k, c, s = h / 9.0, math.cos(turn), math.sin(turn)
    at = lambda u, v, w: np.array((x + k * (c * u - s * v), y + k * (s * u + c * v), z + k * w))
    for f in (-1, 1):
        b.bar(at(0, 0.8 * f, 0.4), at(0, 0.65 * f, 3.6), 0.62 * k, WHITE, 6, rough=0.7)
        b.box(at(0.3, 0.8 * f, 0), (2.0 * k, 1.2 * k, 0.8 * k), suit, turn, rough=0.7)
        e = at(0.3, 2.3 * f, 5.4)
        b.bar(at(0, 1.3 * f, 5.9), e, 0.50 * k, WHITE, 6, rough=0.7)
        b.bar(e, at(0.7, 2.7 * f, 8.2) if up and f > -2 + 2 * b.rng.random() else at(1.2, 1.9 * f, 3.6), 0.46 * k, suit, 6, rough=0.7)
    b.lathe(at(0, 0, 3.2), [(1.25 * k, 0), (1.5 * k, 1.2 * k), (1.45 * k, 2.6 * k), (0.8 * k, 3.3 * k)], WHITE, 10, rough=0.7)
    b.lathe(at(0, 0, 3.9), [(1.56 * k, 0), (1.56 * k, 0.6 * k)], suit, 10, rough=0.6)
    b.box(at(-1.6, 0, 3.6), (1.2 * k, 2.4 * k, 3.2 * k), GREY, turn, rough=0.6)
    b.ball(at(0, 0, 7.6), 1.45 * k, WHITE, 8, rough=0.3, coat=0.6)
    b.ball(at(0.42, 0, 7.6), 1.18 * k, (0.55, 0.30, 0.03), 8, rough=0.08, metal=0.8, coat=1.0)


def before_a_world(at, wide=9.5):
    """Rocks right before the ringed giant, the moon or the dry planet look like dirt on them"""
    d = unit(at)
    return any(d @ unit(polar(q, 1, math.tan(math.radians(e)))) > math.cos(math.radians(w)) for q, e, w in ((303, 11.0, wide), (76, 12.5, wide), (118, 16.0, 5)))


def island(b, at, r, seed, stones, garden=False):
    """A floating piece of rock with crystals that glow"""
    at, g = np.asarray(at, float), np.random.default_rng(seed)
    stone(b, at, r, (0.36, 0.27, 0.19), 44 if r > 45 else 32, seed, island=True, rough_=0.24)
    for k, (c, s, x, y) in enumerate(stones):
        cluster(b, at + (x * r, y * r, r * 0.04), s * r, c, 8)
    for k in range(9):
        a, q = g.uniform(0, 6.28), r * g.uniform(0.25, 0.85)
        stone(b, at + (q * math.cos(a), q * math.sin(a), r * 0.08), r * g.uniform(0.05, 0.13), (0.40, 0.30, 0.21), 10, seed + k)
    for k in range(5):                                                 # crumbs that float below it
        a, q = g.uniform(0, 6.28), r * g.uniform(0.6, 1.4)
        stone(b, at + (q * math.cos(a), q * math.sin(a), -r * g.uniform(0.3, 1.2)), r * g.uniform(0.05, 0.14), (0.34, 0.26, 0.19), 10, seed + 20 + k)
    if garden:
        for k in range(6):
            a, q = g.uniform(0, 6.28), r * g.uniform(0.1, 0.6)
            b.tree(at + (q * math.cos(a), q * math.sin(a), r * 0.05), r * g.uniform(0.25, 0.42), (0.09, 0.26, 0.04), ("round", "fir")[k % 2])


def station(b, m, look, R):
    """The great station: two wheels round a long body, wings with solar cells, arms where ships dock. look = its axis, R = radius of the wheel"""
    m, d = np.asarray(m, float), unit(look)
    u = unit(np.cross(d, (0, 0, 1.0)))
    v = np.cross(u, d)
    v = v if v[2] > 0 else -v
    t = np.linspace(0, 2 * math.pi, 49)
    K = dict(shade=1.0)
    for off, q in ((-0.10, 1.0), (0.62, 0.62)):
        o = m + d * R * off
        ring = [o + R * q * (math.cos(a) * u + math.sin(a) * v) for a in t]
        a = np.linspace(0, 2 * math.pi, 11) + math.pi / 10
        P = [[p + R * 0.095 * (math.cos(e) * unit(p - o) * 0.75 + math.sin(e) * d * 1.25) for e in a] for p in ring]
        net(b, P, lambda i, j: np.where((i % 8 == 0)[..., None], np.array(ORANGE), np.where(((j == 2) | (j == 7))[..., None], np.array(GREY) * 1.3, np.array(WHITE))), HULL, vary=0.10, rough=0.4, **K)
        for s in (-1, 1):                                              # rows of windows
            w = [[p + d * s * R * 0.124 + unit(p - o) * R * e for p in ring] for e in (-0.030, 0.030)]
            net(b, w, DARK, ROOMS, vary=0.3, rough=0.2, **K)
        for k in range(6):
            p = ring[k * 8]
            round_(b, [o + (p - o) * e for e in (0.10, 0.3, 0.5, 0.7, 0.92)], R * 0.036, lambda i, j: np.where((i % 2 == 0)[..., None], np.array(WHITE), np.array(TEAL)), 8, rough=0.4, **K)
            lamp(b, p + unit(p - o) * R * 0.085, R * 0.014, WARM, 6)
            if q == 1.0:
                crate(b, p + unit(p - o) * R * 0.07, (R * 0.16, R * 0.16, R * 0.05), TEAL, axes=(unit(np.cross(d, p - o)), d, unit(p - o)), cell=R * 0.06, rough=0.4, **K)
    s = np.array([-1.05, -0.95, -0.70, -0.55, -0.40, -0.20, 0.0, 0.2, 0.4, 0.60, 0.80, 0.95, 1.10, 1.2])
    r = np.array([0.05, 0.13, 0.15, 0.11, 0.17, 0.19, 0.19, 0.17, 0.14, 0.17, 0.17, 0.12, 0.12, 0.05]) * R
    look_ = np.array([DARK, WHITE, GOLD, WHITE, WHITE, TEAL, WHITE, WHITE, GREY, WHITE, ORANGE, WHITE, DARK])
    round_(b, [m + d * R * q for q in s], r, lambda i, j: np.where((j % 4 == 1)[..., None], look_[i] * 0.6, look_[i]), 20, vary=0.10, rough=0.4, **K)
    for q in (-0.30, -0.10, 0.10, 0.70):
        a = np.linspace(0, 2 * math.pi, 21)
        P = [[m + d * R * (q + e) + R * 0.194 * (math.cos(i) * u + math.sin(i) * v) for i in a] for e in (-0.022, 0.022)]
        net(b, P, DARK, ROOMS, vary=0.3, rough=0.2, **K)
    for k in range(26):                                                # greebles on the body
        a, q = b.rng.uniform(0, 2 * math.pi), b.rng.uniform(-0.65, 0.9)
        n = math.cos(a) * u + math.sin(a) * v
        w = b.rng.uniform(0.03, 0.09, 3) * R
        crate(b, m + d * R * q + n * R * 0.15, (w[0], w[1], R * 0.05 + w[2] * 0.4), (GREY, WHITE, GOLD, DARK)[k % 4], axes=(d, np.cross(n, d), n), cell=R * 0.06, id=VENT if k % 3 == 0 else HULL, **K)
    for q, l, wide in ((-0.80, 1.55, 0.46), (0.88, 1.15, 0.36)):       # the wings
        o = m + d * R * q
        for f in (-1, 1):
            w = unit(u * f + v * 0.12)
            b.bar(o, o + w * R * (l + 0.25), R * 0.018, STEEL, 6, rough=0.4, shade=1)
            for g in (-1, 1):
                x, y = np.linspace(0.30, l + 0.2, 7), np.linspace(0.05, wide, 3)
                P = np.array([[o + w * R * i + d * R * g * j for i in x] for j in y])
                net(b, P, BLUE, CELLS, vary=0.12, rough=0.22, **K)
                n = np.cross(w, d) * R * 0.012
                for e in (P[0], P[-1]):
                    b.bar(e[0], e[-1], R * 0.009, GOLD, 4, shade=1)
                for e in (0, 3, -1):
                    b.bar(P[0, e] + n, P[-1, e] + n, R * 0.008, WHITE, 4, shade=1)
    for k, a in enumerate((0.6, 2.4, 3.9, 5.4)):                       # arms with ships
        n = math.cos(a) * u + math.sin(a) * v
        o = m + d * R * -0.48
        lattice(b, o + n * R * 0.1, o + n * R * 0.62, R * 0.05, R * 0.006, STEEL, R * 0.07)
        crate(b, o + n * R * 0.60, (R * 0.12, R * 0.12, R * 0.09), GOLD, axes=(d, np.cross(n, d), n), cell=R * 0.06, **K)
        shuttle(b, o + n * R * 0.80 - d * R * 0.05, -d, R * 0.16, (ORANGE, TEAL, GOLD, BLUE)[k], 0, n)
    dish(b, m - d * R * 1.12, R * 0.20, -d + v * 0.4)
    b.bar(m + d * R * 1.2, m + d * R * 1.6, R * 0.01, STEEL, 5)
    b.ball(m + d * R * 1.62, R * 0.022, (5, 0.6, 0.2), 8, pattern=43, id=BLINK)


# ---- the eight sides
def rim(b):
    """The edge of the deck: a wall of coloured plates with a strip of light, masts with lamps, machines outside"""
    n = 128
    a = np.linspace(0, 360, n + 1)
    near_dock = lambda x: min(abs((x - q + 180) % 360 - 180) for q in DOCKS)
    colors = np.array([WHITE, TEAL, WHITE, ORANGE])
    for i in range(n):
        if near_dock((a[i] + a[i + 1]) / 2) < 5.6:
            continue
        p, q = polar(a[i], EDGE), polar(a[i + 1], EDGE)
        s = unit(-(p + q))
        at = lambda e, h: np.array([p + s * e + (0, 0, h), q + s * e + (0, 0, h)])
        c = colors[(i // 3) % 4]
        net(b, [at(1.5, 0), at(1.5, 2.2)], GOLD, STRIPES, vary=0, rough=0.5, shade=0.8)
        net(b, [at(1.5, 2.2), at(2.2, 9)], c, HULL, vary=0.05, rough=0.4, shade=0.95)
        net(b, [at(2.2, 9), at(-2.5, 9)], np.array(c) * 0.8, HULL, rough=0.4, shade=1)
        net(b, [at(-2.5, 9), at(-2.5, -12)], GREY, HULL, rough=0.4)
        b.bar(at(1.9, 9.5)[0], at(1.9, 9.5)[0] * 0.12 + at(1.9, 9.5)[1] * 0.88, 0.55, COOL if (i // 3) % 2 else WARM, 5, pattern=255)
    b.lathe((0, 0, -90), [(30, 0), (150, 30), (300, 66), (EDGE + 3, 78)], GREY, 60, rough=0.45, metal=0.4)
    for k in range(24):                                                # masts
        x = 8 + 22.5 / 2 + 15 * k
        if near_dock(x) < 6.5:
            continue
        p, s = polar(x, EDGE + 1), polar(x, -1)
        upright(b, p, [(1.7, 0), (1.7, 11), (0.8, 13), (0.6, 40)], lambda i, j: np.array([ORANGE, DARK, WHITE])[i], 8, vary=0.02, rough=0.35)
        for f in (-1, 1):
            e = p + (0, 0, 40) + s * 5 + polar(x + 90, f * 6)
            b.bar(p + (0, 0, 39), e, 0.45, WHITE, 5, rough=0.35)
            crate(b, e, (2.4, 5.0, 1.0), DARK, math.radians(x), 9)
            b.box(e - (0, 0, 0.5), (2.0, 4.4, 0.45), (5.0, 4.0, 2.4), math.radians(x), pattern=255, bottom=True)
    for k in range(96):                                                # outside: tanks, boxes, vents, pipes; a skirt of machines
        x = 360 * k / 96 + b.rng.uniform(-1, 1)
        if near_dock(x) < 7.5:
            continue
        p, w = polar(x, EDGE + b.rng.uniform(12, 34), -8), b.rng.uniform(9, 20)
        c = (WHITE, GREY, TEAL, GOLD, WHITE, ORANGE, BLUE)[b.rng.integers(7)]
        kind = b.rng.integers(5)
        if kind == 0:
            upright(b, p, [(w * 0.45, 0), (w * 0.45, 8), (w * 0.45, 16), (w * 0.45, 22), (w * 0.3, 27), (0.1, 29)], lambda i, j: np.where((i == 1)[..., None], np.array(c), np.array(WHITE)), 14, rough=0.35)
        elif kind == 1:
            p, q = polar(x - 2.3, EDGE + 18, 8), polar(x + 2.3, EDGE + 18, 8)
            round_(b, [p, p + (q - p) * 0.12, p + (q - p) * 0.5, p + (q - p) * 0.88, q], [1, 7, 7, 7, 1], lambda i, j: np.where((i == 1)[..., None], np.array(c), np.array(WHITE)), 12, rough=0.35, out=(p + q) / 2)
            crate(b, (p + q) / 2 * (1, 1, 0) - (0, 0, 8), (10, 20, 11), DARK, math.radians(x), 10)
        else:
            h = b.rng.uniform(16, 30)
            crate(b, p, (w, w * 1.3, h), c, math.radians(x), 8, rough=0.45)
            crate(b, p + (0, 0, h), (w * 0.5, w * 0.6, b.rng.uniform(2, 7)), DARK, math.radians(x), 6, id=VENT)
            if kind == 4:
                b.bar(p + (0, 0, h), p + (0, 0, h + 22), 0.35, STEEL, 4)
                b.ball(p + (0, 0, h + 22), 0.9, (5, 0.7, 0.2), 6, pattern=43, id=BLINK)
        if k % 3 == 0:
            q = polar(x + 5, EDGE + 9, 2)
            b.bar(polar(x, EDGE + 9, 2), q, 1.4, GOLD, 6, rough=0.35)


def build(night=False):
    sky, ground = (0.22, 0.29, 0.38), (0.09, 0.13, 0.19)
    b, far = Builder(1000, sky, ground, 5), Builder(4000, sky, ground, 6)
    r = b.rng
    rim(b)
    paints = [ORANGE, TEAL, GOLD, RED, BLUE, TEAL, ORANGE, BLUE]
    for k, q in enumerate(DOCKS):
        gate(b, q, EDGE - 16 if k != 4 else EDGE - 10, 66 if k != 4 else 104, 46 if k != 4 else 74, paints[k], k == 4)

    # 8: ships land, behind it the great station
    m = dock(b, 8, 540, 105, 10, ORANGE)
    for f in (-1, 1):
        for i in range(3):
            q = m + polar(98, f * 26) + (0, 0, 0)
    shuttle(b, m + (0, 0, 21), polar(8 + 130, 1), 48, ORANGE, 0)
    for i, j in ((0.5, 0), (-0.6, 0.35), (-0.6, -0.35)):
        w = polar(138, 48 * i) + polar(228, 48 * j)
        b.bar(m + w + (0, 0, 0), m + w + (0, 0, 14), 1.4, STEEL, 6)
        b.cylinder(m + w, 3.4, 1.0, DARK, 10)
    crate(b, m + polar(60, 74), (34, 26, 30), WHITE, math.radians(60), 11, side=ROOMS)
    crate(b, m + polar(60, 74) + (0, 0, 30), (38, 30, 4), TEAL, math.radians(60), 11)
    upright(b, m + polar(60, 74) + (0, 0, 34), [(6, 0), (5, 20), (13, 28), (14, 38), (10, 42), (0.1, 45)], lambda i, j: np.array([WHITE, WHITE, DARK, ORANGE, ORANGE])[i], 16)
    satellite(b, polar(-8, 760, 165), 100, 0.4, 0.5)

    # 53: the loop of the tube track
    m = dock(b, 53, 560, 95, 0, TEAL)
    d, s = polar(53, 1), polar(143, 1)
    t = np.linspace(0, 2 * math.pi, 40)
    L = [m + d * 5 + s * (74 * math.sin(q)) + d * (q / math.pi - 1) * 21 + (0, 0, 24 + 74 * (1 - math.cos(q))) for q in t]
    U = [(m + d * 5 + (0, 0, 98)) - p for p in L]
    e0 = [L[0] - s * k for k in np.linspace(330, 25, 9)]
    e1 = [L[-1] + s * k for k in np.linspace(25, 420, 11)]
    bend = lambda p, k: p - d * (np.dot(p - m, s) ** 2 / 1100) * 1.0 + (0, 0, 26 * math.sin(abs(np.dot(p - m, s)) / 90) ** 2)
    way = [bend(p, 0) for p in e0] + L + [bend(p, 0) for p in e1]
    ups = [(0, 0, 90.0)] * len(e0) + U + [(0, 0, 90.0)] * len(e1)
    W, T, V = glass_tube(b, way, 15.5, up=ups)
    n = len(W)
    for q, c in ((0.20, ORANGE), (0.27, GOLD), (0.42, RED), (0.52, BLUE), (0.80, ORANGE), (0.88, TEAL)):
        i = int(q * n)
        pod(b, W[i] - V[i] * 5, T[i], V[i], 11, c)
    for q in np.linspace(0.02, 0.98, 12):
        i = int(q * (n - 1))
        if W[i][2] < 60:
            b.bar(W[i] * (1, 1, 0) - (0, 0, 30), W[i] - V[i] * 16, 2.2, STEEL, 8, rough=0.4)
    for f in (-1, 1):
        lattice(b, m + s * f * 88 + d * 6, m + s * f * 88 + d * 6 + (0, 0, 118), 9, 0.8, GOLD, 12)
        b.bar(m + s * f * 88 + d * 6 + (0, 0, 98), m + s * f * 74 + d * 6 + (0, 0, 98), 1.6, GOLD, 6)
        lamp(b, m + s * f * 88 + d * 6 + (0, 0, 121), 3.5, WARM, 10)

    # 98: gardens
    m = dock(b, 98, 550, 125, 6, TEAL)
    s, d = polar(188, 1), polar(98, 1)
    dome(b, m + d * 25, 74, 3)
    dome(b, m - s * 84 - d * 25, 34, 4)
    dome(b, m + s * 84 - d * 25, 38, 7)
    for f in (-1, 1):
        round_(b, [m + s * f * 28 + d * 6 + (0, 0, 8), m + s * f * 62 + d * 0 + (0, 0, 8)], 7, WHITE, 12, id=HULL)
    # 143: rockets
    m = dock(b, 143, 560, 115, 0, RED)
    s, d = polar(233, 1), polar(143, 1)
    for k in range(3):
        upright(b, m + (0, 0, 0), [(52 - 9 * k, 3 * k), (50 - 9 * k, 3 * k + 3), (36 - 9 * k, 3 * k + 3.1)], (GREY, WHITE, DARK)[k], 24, id=HULL)
    rocket(b, m + (0, 0, 9), 146, RED, TEAL)
    tower(b, m + s * 46 + d * 12, 146, math.atan2(-s[1], -s[0]), GOLD)
    m2 = dock(b, 128, 800, 80, 12, GOLD)
    rocket(b, m2 + (0, 0, 2), 150, BLUE, GOLD)
    tower(b, m2 + polar(38, 38), 150, math.radians(218), RED)
    for k in range(5):
        p = m + polar(143 + 165 + 14 * k, 92)
        upright(b, p, [(8, 0), (8, 12), (8, 24), (5, 30), (0.1, 32)], lambda i, j: np.array([WHITE, (TEAL, GOLD)[k % 2], WHITE, WHITE])[i], 14, rough=0.3)
    # 188: before the blue planet: a round deck with small parked ships
    m = dock(b, 188, 545, 100, -4, BLUE)
    s, d = polar(278, 1), polar(188, 1)
    for i, c in ((-1, TEAL), (0, ORANGE), (1, GOLD)):
        shuttle(b, m + s * i * 52 + (0, 0, 8.5) - d * (18 if i else -12), -d + s * i * 0.25, 24, c, 0)
        b.cylinder(m + s * i * 52 - d * (18 if i else -12), 9, 3.2, DARK, 14)
    for f in (-1, 1):
        lattice(b, m + s * f * 84 + d * 20, m + s * f * 84 + d * 20 + (0, 0, 78), 7, 0.6, WHITE, 9)
        b.ball(m + s * f * 84 + d * 20 + (0, 0, 80), 2.2, (5, 0.6, 0.2), 8, pattern=43, id=BLINK)
        crate(b, m + s * f * 84 + d * 20 + (0, 0, 60), (3, 22, 14), DARK, math.radians(188), 11)
        net(b, [np.linspace(m + s * f * 84 + d * 18 + s * k + (0, 0, 61), m + s * f * 84 + d * 18 - s * k + (0, 0, 61), 5) + (0, 0, z) for k in (10,) for z in (0, 12)], GOLD, ARROWS, vary=0, shade=1)
    # 233: islands with crystals
    AQUA, HONEY, DEEP = (0.05, 0.60, 0.62), (0.90, 0.48, 0.05), (0.04, 0.26, 0.80)
    m = dock(b, 233, 470, 46, 4, TEAL, sides=20)
    cluster(b, m, 34, AQUA, 9)                                         # seen through the gate
    for f in (-1, 1):
        cluster(b, m + polar(323, f * 27), 20, (HONEY, DEEP)[f > 0], 6)
    island(b, polar(233, 640, 138), 92, 11, [(AQUA, 0.62, -0.1, 0.1), (HONEY, 0.34, 0.45, -0.35), (DEEP, 0.36, -0.5, -0.25)])
    island(b, polar(216, 760, 128), 66, 12, [(HONEY, 0.66, 0.0, 0.0), (AQUA, 0.32, 0.4, 0.3)], True)
    island(b, polar(252, 690, 118), 58, 13, [(DEEP, 0.66, 0.0, 0.0), (AQUA, 0.35, -0.4, 0.3)], True)
    island(b, polar(247, 880, 318), 60, 14, [(AQUA, 0.7, 0, 0)])
    island(b, polar(346, 700, 95), 52, 15, [(AQUA, 0.70, 0.0, 0.0), (HONEY, 0.38, 0.35, -0.35)], True)
    island(b, polar(112, 820, 175), 50, 16, [(HONEY, 0.62, 0.0, 0.0), (AQUA, 0.36, -0.4, 0.2)], True)
    island(b, polar(165, 850, 95), 50, 17, [(AQUA, 0.75, 0.0, 0.0), (DEEP, 0.4, 0.4, 0.1)])
    # 278: the cargo dock with its crane
    m = dock(b, 278, 555, 120, 2, ORANGE)
    s, d = polar(8, 1), polar(278, 1)
    for i in range(6):
        for j in range(int((3, 2, 4, 1, 3, 2)[i])):
            crate(b, m + s * (-84 + 33 * i) + d * (30 + r.uniform(-3, 3)) + (0, 0, 15.2 * j), (30, 15, 15), (TEAL, ORANGE, WHITE, BLUE, GOLD, RED)[(i * 5 + j * 2) % 6], math.radians(8) + r.uniform(-0.04, 0.04), 7.5, side=VENT, rough=0.5)
    for f in (-1, 1):
        for g in (-1, 1):
            lattice(b, m + s * f * 70 + d * (18 + g * 30), m + s * f * 62 + d * (18 + g * 10) + (0, 0, 112), 6, 0.7, ORANGE, 9)
    lattice(b, m - s * 105 + d * 18 + (0, 0, 116), m + s * 118 + d * 18 + (0, 0, 116), 12, 0.9, ORANGE, 12)
    crate(b, m + s * 20 + d * 18 + (0, 0, 104), (18, 18, 9), GOLD, math.radians(8), 9, side=STRIPES)
    for f in (-1, 1):
        b.bar(m + s * (20 + f * 6) + d * 18 + (0, 0, 104), m + s * (20 + f * 10) + d * 18 + (0, 0, 84), 0.4, STEEL, 4)
    crate(b, m + s * 20 + d * 18 + (0, 0, 69), (30, 15, 15), RED, math.radians(8), 7.5, side=VENT)
    shuttle(b, polar(264, 660, 250), polar(8, 1) + (0, 0, 0.1), 46, TEAL, 0.9)
    # 323: dishes that listen
    m = dock(b, 323, 550, 115, 4, BLUE)
    s, d = polar(53, 1), polar(323, 1)
    for i, j, q, h in ((0, 24, 50, 46), (-78, -6, 27, 26), (76, 2, 32, 30)):
        p = m + s * i + d * j
        upright(b, p, [(q * 0.42, 0), (q * 0.36, h * 0.25), (q * 0.13, h * 0.35), (q * 0.12, h)], lambda i_, j_: np.array([WHITE, BLUE, WHITE])[i_], 16)
        dish(b, p + (0, 0, h + q * 0.25), q, -d * 0.75 + s * (0.25 - i * 0.006) + (0, 0, 0.62), n=30, rings=6)
    crate(b, m + s * 36 - d * 34, (30, 20, 18), WHITE, math.radians(323), 9, side=ROOMS)
    satellite(b, polar(91, 760, 285), 105, -0.5, 0.35)
    satellite(b, polar(181, 820, 200), 105, 0.5, -0.4)
    # who watches
    suits = (ORANGE, TEAL, GOLD, BLUE, RED)
    for k, q in enumerate(DOCKS):
        for f in (-1, 1):
            for j in range(int(r.integers(2, 5))):
                p = polar(q + f * r.uniform(8.5, 17), r.uniform(338, 346))
                crew(b, p[0], p[1], 0, math.radians(q + 180) + r.uniform(-0.6, 0.6), suits[int(r.integers(5))], r.random() < 0.45, r.uniform(8.5, 10.5))
    # ships on their way
    for deg, q, z, turn, size, c in ((172, 760, 150, 262, 30, TEAL), (200, 640, 120, 100, 26, ORANGE), (104, 640, 175, 20, 28, GOLD), (39, 640, 235, 130, 30, RED), (66, 800, 235, 160, 34, TEAL), (290, 800, 235, 200, 36, ORANGE), (350, 620, 262, 265, 28, GOLD)):
        shuttle(b, polar(deg, q, z), polar(turn, 1) + (0, 0, r.uniform(-0.1, 0.25)), size, c, 1.0)
    # rocks near by
    for k in range(46):
        a, q = r.uniform(0, 360), r.uniform(640, 960)
        p, big, tone, form = polar(a, q, r.uniform(20, 330)), r.uniform(3, 12), r.uniform(0.7, 1.25), r.uniform(0.7, 1.2, 3)
        if not before_a_world(p):
            stone(b, p, big, np.array((0.34, 0.28, 0.22)) * tone, 14, k * 7, form, craters=2)
    # far away: the great station, a second one, the belt of rocks
    station(far, polar(24, 1500, 262), (-0.66, -0.62, 0.20), 225)
    station(far, polar(262, 3000, 520), (0.5, 0.7, 0.25), 210)
    g = far.rng
    for k in range(250):
        a = g.uniform(0, 360)
        q = g.uniform(1150, 3300)
        el = 9 + 7 * math.sin(math.radians(a - 160)) + g.normal() * 2.4
        big = min(g.pareto(2.2) * 9 + 6, 70) * q / 1500
        n = 22 if big > 45 else 14 if big > 18 else 8
        if before_a_world(polar(a, q, q * math.tan(math.radians(el)))):
            continue
        stone(far, polar(a, q, q * math.tan(math.radians(el))), big, np.array((0.36, 0.28, 0.21) if g.random() < 0.7 else (0.24, 0.26, 0.29)) * g.uniform(0.7, 1.3), n, 1000 + k * 7, g.uniform(0.65, 1.2, 3), craters=5 if n > 20 else 2 if n > 12 else 0)
    for deg, q, el, turn, size in ((185, 1900, 12, 280, 60), (150, 2400, 8, 230, 80), (310, 2100, 5, 50, 70), (45, 2300, 16, 140, 70), (100, 2000, 10, 190, 60), (226, 1800, 23, 330, 60)):
        shuttle(far, polar(deg, q, q * math.tan(math.radians(el))), polar(turn, 1) + (0, 0, 0.1), size, (ORANGE, TEAL)[deg % 2], 1.6)
    far.ball((0, 0, 0), 3800, (0, 0, 0), 32, pattern=42)
    for one in (b, far):                                               # the big planet lights the side that looks to it
        to = unit(polar(206, 1, 0.05))
        for a in one.v:
            on = a["stuff"][:, 2] != 255
            n = a["normal"][:, :3].astype(float) / 127
            a["light"][:, :3] += (on[:, None] * (0.10 + np.clip(0.35 + 0.65 * (n @ to), 0, 1)[:, None] * (0.34, 0.44, 0.54))).astype(np.float32)
    pools = [(0, 0, 230.0, (0.06, 0.09, 0.12))] + [(*polar(q, 318)[:2], 42.0, (0.30, 0.24, 0.13)) for q in DOCKS] + [(*polar(233, 420)[:2], 120.0, (0.03, 0.14, 0.15))]
    return dict(near=b.mesh(), far=far.mesh(), light=np.array(sky), pools=pools)
