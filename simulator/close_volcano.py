"""What stands close around the paper on the island of fire: small things of miners and explorers, then carts, bones and tents, then temple, fortress, mine, village and pools.

Every piece is built around its own middle, on z = 0, and looks to -y. b.put(...) moves everything that is built inside of it (place, turn, tip, size)."""
import math
from contextlib import contextmanager

import numpy as np

import place_volcano as P
from build3d import Builder

SKY, GROUND = tuple(1.6 * q for q in (0.23, 0.29, 0.37)), tuple(1.5 * q for q in (0.21, 0.115, 0.07))      # as the near things of the place
WOOD, IRON, STONE = np.array(P.WOOD), np.array(P.IRON), np.array(P.STONE)
TEAL, CREAM, RUST, MUSTARD = np.array((0.02, 0.27, 0.29)), np.array((0.86, 0.78, 0.60)), np.array((0.40, 0.085, 0.03)), np.array((0.80, 0.44, 0.03))
ROPE, BONE, ASH, DRY, GREEN, BLACK = np.array((0.46, 0.34, 0.19)), np.array((0.74, 0.65, 0.48)), np.array((0.13, 0.105, 0.09)), np.array((0.46, 0.32, 0.10)), np.array((0.09, 0.21, 0.035)), np.array((0.012, 0.010, 0.010))
SAND = np.array((0.36, 0.235, 0.135))
GLOW = (0.55, 0.15, 0.03)
TAU = 2 * math.pi


class B(Builder):
    """A Builder with a movable corner of the world"""
    def __init__(self, seed):
        super().__init__(120, SKY, GROUND, seed)
        self.m, self.o = np.eye(3), np.zeros(3)

    def add(self, P_, N, I, color, **k):
        super().add(np.asarray(P_, float) @ self.m.T + self.o, np.asarray(N, float) @ self.m.T, I, color, **k)

    @contextmanager
    def put(self, x=0.0, y=0.0, z=0.0, turn=0.0, tip=0.0, lean=0.0, big=1.0):
        """tip = nods forward to -y, lean = falls over to +x, then turn around the vertical axis"""
        old, (c, s), (d, t), (e, u) = (self.m, self.o), *((math.cos(q), math.sin(q)) for q in (turn, tip, lean))
        m = np.array(((c, -s, 0), (s, c, 0), (0, 0, 1))) @ np.array(((1, 0, 0), (0, d, -t), (0, t, d))) @ np.array(((e, 0, u), (0, 1, 0), (-u, 0, e)))
        self.o = self.o + self.m @ np.array((x, y, z), float)
        self.m = self.m @ m * big
        yield self
        self.m, self.o = old


# ---- shapes
def code(red, away, green=0.0):
    """The colour that pattern 30 reads: how red the rock is, how far the lava is (cm, below 0 = in it), how green it is"""
    return np.stack(np.broadcast_arrays(np.clip(red, 0, 1), np.clip(0.5 + np.asarray(away, float) / 60, 0, 1), np.clip(green, 0, 1)), -1) ** 2


def sheet(b, X, color, up=None, **k):
    """A grid of corners X (m, n, 3) as one smooth skin"""
    m, n = X.shape[:2]
    N = np.cross(np.gradient(X, axis=1), np.gradient(X, axis=0))
    if up is not None:
        N *= np.where((N @ np.asarray(up, float)) < 0, -1, 1)[..., None]
    g = np.arange((m - 1) * n).reshape(m - 1, n)[:, :-1].ravel()
    c = np.asarray(color, float)
    b.add(X.reshape(-1, 3), N.reshape(-1, 3), np.concatenate([np.stack([g, g + 1, g + n + 1], 1), np.stack([g, g + n + 1, g + n], 1)]), c.reshape(-1, 3) if c.ndim == 3 else c, **k)


def patch(b, rx, ry, z=0.4, color=ASH, at=(0, 0), rings=4, n=30, wob=0.16, **k):
    """A thin piece of ground with an uneven edge. z = height or f(x, y, t), color = one or f(x, y, t); t = 0 in the middle, 1 at the edge"""
    s = b.rng.uniform(0, 90)
    t, a = np.meshgrid(np.linspace(0, 1, rings + 1), np.linspace(0, TAU, n + 1), indexing="ij")
    c, q = np.cos(a), np.sin(a)
    edge = (np.abs(c) ** 2.7 + np.abs(q) ** 2.7) ** (-1 / 2.7) * (1 - wob + 2 * wob * (P.cloud(c * 1.7 + s, q * 1.7 + s, 3, 3) - 0.5))
    x, y = rx * t * edge * c, ry * t * edge * q
    h = z(x, y, t) if callable(z) else z * (1 - t ** 5)
    X = np.stack([x + at[0], y + at[1], np.where(t > 0.999, -0.25, h)], 2)
    N = np.cross(np.gradient(X, axis=0), np.gradient(X, axis=1))
    N[:, 0] = N[:, -1] = N[:, 0] + N[:, -1]
    N[0] = (0, 0, 1)
    N *= np.sign(N[..., 2:] + 1e-9)
    col = np.broadcast_to(color(x, y, t) if callable(color) else color, X.shape)
    g = np.arange(rings * (n + 1)).reshape(rings, n + 1)[:, :-1].ravel()
    b.add(X.reshape(-1, 3), N.reshape(-1, 3), np.concatenate([np.stack([g, g + n + 1, g + n + 2], 1), np.stack([g, g + n + 2, g + 1], 1)]), col.reshape(-1, 3), shade=1.0, **dict(dict(pattern=22, rough=0.92), **k))


def ground(b, rx, ry, z=0.4, red=0.35, at=(0, 0), **k):
    """Rock of the island as a patch"""
    patch(b, rx, ry, z, lambda x, y, t: code(red + 0.25 * P.cloud(x / 9 + rx, y / 9, 5, 3), 90 + 0 * x), at, pattern=30, id=0, **k)


def sandy(b, rx, ry, z=0.4, tone=1.0, at=(0, 0), **k):
    patch(b, rx, ry, z, lambda x, y, t: SAND * tone * (0.75 + 0.5 * P.cloud(x / 6 + rx, y / 6, 8, 3))[..., None], at, pattern=3, **k)


def tube(b, way, rad, color, n=7, cap=True, **k):
    """A bent bar of changing thickness along way (m, 3); rad = one for every point or (m, n + 1)"""
    w = np.asarray(way, float)
    r = np.asarray(rad, float)
    r = np.repeat(np.broadcast_to(r, len(w))[:, None], n + 1, 1) if r.ndim < 2 else r
    t = np.gradient(w, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
    ref = np.eye(3)[np.argmin(np.abs(t).sum(0))]
    u = np.cross(t, ref)
    u /= np.linalg.norm(u, axis=1)[:, None] + 1e-9
    v, a = np.cross(t, u), np.linspace(0, TAU, n + 1)
    N = np.cos(a)[None, :, None] * u[:, None] + np.sin(a)[None, :, None] * v[:, None]
    g = np.arange((len(w) - 1) * (n + 1)).reshape(-1, n + 1)[:, :-1].ravel()
    b.add((w[:, None] + N * r[..., None]).reshape(-1, 3), N.reshape(-1, 3), np.concatenate([np.stack([g, g + 1, g + n + 2], 1), np.stack([g, g + n + 2, g + n + 1], 1)]), color, **k)
    for e, s in ((0, -1), (-1, 1)) if cap else ():
        if r[e].max() > 0.12:
            b.add(np.vstack([w[e], w[e][None] + N[e] * r[e][:, None]]), np.tile(t[e] * s, (n + 2, 1)), [(0, i + 1, i + 2) for i in range(n)], np.asarray(color) * 1.25 if np.ndim(color) == 1 or np.shape(color) == (3,) else (0.2, 0.15, 0.1), **k)


def log(b, a, c, r, color=WOOD, n=7, r2=None, **k):
    tube(b, [a, c], [r, r if r2 is None else r2], np.asarray(color), n, **dict(dict(pattern=3, rough=0.85), **k))


def fan(b, Q, color, n=None, **k):
    """A flat face with any number of corners"""
    Q = np.asarray(Q, float)
    m = Q.mean(0)
    n = np.cross(Q[1] - Q[0], Q[2] - Q[1]) if n is None else n
    b.add(np.vstack([m, Q, Q[:1]]), np.tile(np.asarray(n, float), (len(Q) + 2, 1)), [(0, i + 1, i + 2) for i in range(len(Q))], color, **k)


def cut(b, q, y0, y1, color, side=None, **k):
    """An outline q = [(x, z), ...] cut out of a board that reaches from y0 (front) to y1"""
    q = np.asarray(q, float)
    m = q.mean(0)
    for y, s in ((y0, -1), (y1, 1)):
        fan(b, [(x, y, z) for x, z in q], color, (0, s, 0), **k)
    for (x, z), (u, w) in zip(q, np.roll(q, -1, 0)):
        n = np.array((w - z, 0, x - u))
        n = n if n @ ((x + u) / 2 - m[0], 0, (z + w) / 2 - m[1]) > 0 else -n
        b.add([(x, y0, z), (u, y0, w), (u, y1, w), (x, y1, z)], np.tile(n, (4, 1)), [(0, 1, 2), (0, 2, 3)], color if side is None else side, **k)


def gem(b, p, h, r, color, lean=(0, 0), turn=0.0, sides=6):
    """A crystal: a column with sides that ends in a point"""
    p, a = np.asarray(p, float), turn + np.arange(sides + 1) * TAU / sides
    low = np.stack([p[0] + r * 0.85 * np.cos(a), p[1] + r * 0.85 * np.sin(a), p[2] + 0 * a], 1)
    high = low * (1, 1, 1) + np.stack([0.18 * r * np.cos(a) + lean[0] * h * 0.72, 0.18 * r * np.sin(a) + lean[1] * h * 0.72, 0 * a + h * 0.72], 1)
    tip = p + (lean[0] * h + 0.15 * r, lean[1] * h, h)
    for i in range(sides):
        n = np.array((math.cos(a[i] + TAU / sides / 2), math.sin(a[i] + TAU / sides / 2), 0.1))
        c = np.asarray(color) * (0.72 + 0.5 * ((i * 5) % 3) / 2)
        b.add([low[i], low[i + 1], high[i + 1], high[i]], np.tile(n, (4, 1)), [(0, 1, 2), (0, 2, 3)], np.array([c * 0.55, c * 0.55, c, c]), rough=0.12, coat=1.0, shade=1.0)
        b.add([high[i], high[i + 1], tip], np.tile(n + (0, 0, 0.8), (3, 1)), [(0, 1, 2)], c * 1.35, rough=0.10, coat=1.0, shade=1.0)


def rock(b, x, y, s, tone=1.0, z=None, flat=0.72, n=8, color=ASH, wide=1.0):
    """A loose stone like the ones of the place"""
    with b.put(x, y, s * flat * 0.42 if z is None else z, b.rng.uniform(0, TAU)):
        b.ball((0, 0, 0), s, np.asarray(color) * tone * b.rng.uniform(0.85, 1.2), n, squash=flat, bumps=0.32, pattern=22, rough=0.9)


def crag(b, x, y, rx, ry, h, top=0.5, n=16, m=9, red=0.25, z=-1.0, hot=None, lean=(0, 0), bend=0.8, stone=None):
    """A piece of cliff: top = how wide it still is at its top against its foot. hot = distance to lava as f(t)"""
    s = b.rng.uniform(0, 60)
    t, a = np.meshgrid(np.linspace(0, 1, m), np.linspace(0, TAU, n + 1), indexing="ij")
    q = np.where(t < 0.86, 1 - (1 - top) * (t / 0.86) ** bend, top * np.sqrt(np.clip((1 - t) / 0.14, 0, 1)))
    q = q * (0.70 + 0.62 * P.ridged(np.cos(a) * 1.4 + s, np.sin(a) * 1.4 + t * 1.1 + s, 4, 3)) * (1 + 0.07 * np.sin(t * 17 + s))
    lift = (0.90 + 0.22 * P.noise(np.cos(a) * 1.3 + s, np.sin(a) * 1.3 + s, 2)) if top > 0.2 else 1.0
    X = np.stack([x + rx * q * np.cos(a) + lean[0] * t ** 1.5 * h, y + ry * q * np.sin(a) + lean[1] * t ** 1.5 * h, z + (h - z) * np.where(t < 0.999, np.minimum(t / 0.93, 1) * lift, 1.0)], 2)
    N = np.cross(np.gradient(X, axis=1), np.gradient(X, axis=0))
    N[:, 0] = N[:, -1] = N[:, 0] + N[:, -1]
    N[-1] = (0, 0, 1)
    g = np.arange((m - 1) * (n + 1)).reshape(m - 1, n + 1)[:, :-1].ravel()
    b.add(X.reshape(-1, 3), N.reshape(-1, 3), np.concatenate([np.stack([g, g + 1, g + n + 2], 1), np.stack([g, g + n + 2, g + n + 1], 1)]), (code(red + 0.12 + 0.30 * (1 - t), 90.0 if hot is None else hot(t)) if stone is None else np.broadcast_to(stone, X.shape)).reshape(-1, 3), pattern=30 if stone is None else 22, id=0, rough=0.85, shade=(0.80 + 0.55 * t).reshape(-1))


def blocks(b, x0, x1, y, z0, high, deep=3.0, size=(5.0, 2.7), color=STONE, hole=None, loose=0.35, **k):
    """A wall of cut stones along x, its middle at y. high = height or f(x); hole(x, z) True = no stone there"""
    r, rows = b.rng, int(math.ceil((max(high(q) for q in np.linspace(x0, x1, 25)) if callable(high) else high) / size[1] - 0.01))
    k = dict(dict(pattern=4, rough=0.88), **k)
    for j in range(rows):
        n = max(int(round((x1 - x0) / size[0])), 1)
        e = np.linspace(x0, x1, n + 1) if j % 2 == 0 else np.concatenate([[x0], (np.linspace(x0, x1, n + 1)[1:] + np.linspace(x0, x1, n + 1)[:-1]) / 2, [x1]])
        for u, v in zip(e, e[1:]):
            m = (u + v) / 2
            if (callable(high) and (j + 0.6) * size[1] > high(m)) or (hole and hole(m, (j + 0.5) * size[1])):
                continue
            b.box((m, y - r.uniform(0, loose), z0 + j * size[1]), ((v - u) * 0.985, deep, size[1] * 0.99), np.asarray(color) * r.uniform(0.68, 1.22), bottom=hole is not None and hole(m, (j - 0.5) * size[1]), **k)


def arch(b, x, y, z, r, thick, deep, n=9, color=STONE):
    """A round arch of wedge stones, its middle (of the circle) at x, z"""
    for i in range(n):
        a, c = math.pi * (i + 0.02) / n, math.pi * (i + 0.98) / n
        cut(b, [(x + q * math.cos(w), z + q * math.sin(w)) for q, w in ((r, a), (r + thick, a), (r + thick, c), (r, c))], y - deep / 2, y + deep / 2, np.asarray(color) * b.rng.uniform(0.85, 1.35), pattern=4, rough=0.85)


def tower(b, x, y, r, h, color=STONE, n=14, course=3.0, taper=0.9, ragged=0.0):
    """A round tower of stones; ragged = how much its broken top goes up and down"""
    rows, a = int(h / course), np.linspace(0, TAU, n + 1)
    lim = h - ragged * (0.5 + 0.5 * np.sin(a[:-1] * 1.0 + 2.2)) - ragged * 0.35 * b.rng.random(n)
    for j in range(rows):
        q, w, e = r * (1 - (1 - taper) * j / rows), r * (1 - (1 - taper) * (j + 1) / rows), a + 0.5 * (j % 2) * TAU / n
        for i in range(n):
            if (j + 0.5) * course < lim[i]:
                k = b.rng.uniform(-0.12, 0.22)
                b.quad([(x + (q + k) * math.cos(e[i]), y + (q + k) * math.sin(e[i]), j * course), (x + (q + k) * math.cos(e[i + 1]), y + (q + k) * math.sin(e[i + 1]), j * course), (x + (w + k) * math.cos(e[i + 1]), y + (w + k) * math.sin(e[i + 1]), (j + 1) * course), (x + (w + k) * math.cos(e[i]), y + (w + k) * math.sin(e[i]), (j + 1) * course)], np.asarray(color) * b.rng.uniform(0.68, 1.2), pattern=4, rough=0.88)
    b.lathe((x, y, 0), [(r * 0.90, 0), (r * 0.90 * taper, h - ragged * 1.2 - 0.5), (0, h - ragged * 1.2 - 0.4)], np.asarray(color) * 0.55, n, smooth=False, pattern=4, rough=0.9)


def shine(b, x, y, z, rx, rz, inner, outer=(0.01, 0.006, 0.004), n=16, floor=None):
    """Light that comes from inside of a dark opening: bright in the middle, dark at the edge"""
    a = np.linspace(0, TAU, n + 1)
    q = np.array((0, 0.35, 0.68, 1.0))
    X = np.array([[(x + rx * r * math.cos(w), y, max(z + rz * r * math.sin(w), z - rz if floor is None else floor)) for w in a] for r in q])
    k = np.array((1.0, 0.45, 0.10, 0.0))[:, None, None]
    sheet(b, X, np.repeat(np.asarray(inner) * k + np.asarray(outer) * (1 - k), n + 1, 1), (0, -1, 0), pattern=255)


# ---- small things that many pieces use
def fire(b, p, s=1.0, tongues=5):
    """Flames that stand on p, about 3 s high"""
    r = b.rng
    for i in range(tongues):
        a, q = TAU * i / max(tongues - 1, 1), 0 if i == 0 else 0.55 * s
        h, w = s * (3.0 if i == 0 else r.uniform(1.3, 2.2)), s * (0.72 if i == 0 else 0.45)
        x, y, z = p[0] + q * math.cos(a), p[1] + q * math.sin(a), p[2]
        way = [(x + 0.22 * s * math.sin(2.6 * t + i) * t, y, z + h * t) for t in (0, 0.22, 0.5, 0.78, 1)]
        c = np.array([(5.0, 2.7, 0.55), (5.0, 2.3, 0.36), (4.4, 1.45, 0.16), (3.4, 0.75, 0.05), (2.4, 0.35, 0.02)])
        tube(b, way, [w * 0.6, w, w * 0.78, w * 0.36, 0.01], np.repeat(c, 7, 0), 6, False, pattern=255)


def man(b, x, y, z=0.0, turn=0.0, shirt=TEAL, legs=(0.10, 0.075, 0.055), hat="brim", arms=(0.35, 0.35), sit=False, big=1.0, skin=(0.42, 0.22, 0.13)):
    """A person about 5.4 cm high; arms = how far each is lifted to the front (0 down, 1 straight forward, 2 up)"""
    shirt = np.asarray(shirt, float)
    with b.put(x, y, z, turn, big=big):
        d = -1.6 if sit else 0
        for s in (-1, 1):
            if sit:
                log(b, (0.38 * s, 0, 2.3 + d), (0.42 * s, -1.6, 2.35 + d), 0.36, legs, 6, pattern=0)
                log(b, (0.42 * s, -1.6, 2.35 + d), (0.42 * s, -1.7, 0.6 + d), 0.30, legs, 6, pattern=0)
            else:
                log(b, (0.50 * s, 0.05, 0.2), (0.34 * s, 0, 2.5), 0.30, legs, 6, 0.38, pattern=0)
                b.box((0.52 * s, -0.18, 0), (0.55, 1.0, 0.4), (0.03, 0.022, 0.018))
            q = arms[(s + 1) // 2]
            hand = (1.05 * s + 0.12 * s, -1.75 * math.sin(q * math.pi / 2) - 0.1, 3.95 + d - 1.75 * math.cos(q * math.pi / 2))
            log(b, (0.78 * s, 0, 4.0 + d), hand, 0.27, shirt * 0.9, 5, 0.22, pattern=0)
            b.ball(hand, 0.27, skin, 6)
        b.lathe((0, 0, 2.2 + d), [(0.62, 0), (0.66, 0.5), (0.86, 1.6), (0.72, 1.95), (0.26, 2.15), (0.25, 2.4)], shirt, 9, squash=0.68, rough=0.8)
        b.ball((0, 0, 5.0 + d), 0.55, skin, 8, squash=1.12, rough=0.6)
        if hat == "helm":
            b.lathe((0, 0, 5.08 + d), [(0.74, 0), (0.64, 0.08), (0.56, 0.42), (0.28, 0.66), (0, 0.72)], MUSTARD, 9, rough=0.35, coat=0.6)
            b.box((0, -0.62, 5.22 + d), (0.34, 0.22, 0.3), (4.0, 3.0, 1.6), pattern=255)
        elif hat == "brim":
            b.lathe((0, 0, 5.2 + d), [(1.12, 0.0), (0.60, 0.10), (0.52, 0.55), (0, 0.62)], (0.50, 0.36, 0.17), 9, rough=0.9)


def crate(b, x, y, z=0.0, s=3.0, turn=0.0, tone=1.0, high=None):
    h, w = s if high is None else high, WOOD * 1.55 * tone
    with b.put(x, y, z, turn):
        b.box((0, 0, 0.05), (s * 0.94, s * 0.94, h * 0.95), w * 0.72, pattern=3, rough=0.85)
        for u in (-1, 1):
            for v in (-1, 1):
                b.box((u * s * 0.45, v * s * 0.45, 0), (s * 0.13, s * 0.13, h), w * 1.15, pattern=3, rough=0.8)
        for q in (0, 1, 2, 3):
            with b.put(turn=q * math.pi / 2):
                for zz in (0.0, h * 0.87):
                    b.box((0, -s * 0.47, zz), (s * 0.8, s * 0.09, h * 0.13), w * 1.1, pattern=3, rough=0.8)


def barrel(b, x, y, z=0.0, r=1.5, h=4.2, color=None, lying=None):
    with b.put(x, y, z + (r if lying is not None else 0), lying or 0.0, math.pi / 2 if lying is not None else 0.0):
        with b.put(0, 0, -h / 2 if lying is not None else 0):
            b.lathe((0, 0, 0), [(r * 0.84, 0), (r, h * 0.35), (r, h * 0.65), (r * 0.84, h), (0, h * 0.985)], WOOD * 1.3 if color is None else color, 11, pattern=3, rough=0.75)
            for q in (0.14, 0.80):
                b.lathe((0, 0, h * q), [(r * 0.955, 0), (r * 0.965, h * 0.07)], IRON * 1.6, 11, metal=1.0, rough=0.45)


def tuft(b, x, y, h=3.0, n=9, color=DRY, z=0.0):
    r = b.rng
    for _ in range(n):
        a, q = r.uniform(0, TAU), r.uniform(0.6, 1.1)
        d, w = np.array((math.cos(a), math.sin(a), 0)), np.array((-math.sin(a), math.cos(a), 0)) * 0.055 * h
        p, l = np.array((x, y, z - 0.1)) + d * 0.08 * h, h * q
        m = p + d * l * 0.22 + (0, 0, l * 0.62)
        c = np.asarray(color) * r.uniform(0.65, 1.35)
        b.quad([p - w, p + w, m + w * 0.7, m - w * 0.7], c, pattern=3, rough=0.9, shade=0.85)
        b.add([m - w * 0.7, m + w * 0.7, p + d * l * 0.62 + (0, 0, l)], np.tile((d[0], d[1], 0.7), (3, 1)), [(0, 1, 2)], c * 1.2, rough=0.9, shade=1.0)


def cloth(b, a, along, long, high, colors, wave=0.5, parts=6, tail=True):
    """A flag that begins at a (its upper corner at the pole) and flies along"""
    a, along = np.asarray(a, float), np.asarray(along, float) / np.linalg.norm(along)
    side = np.array((-along[1], along[0], 0))
    t = np.linspace(0, 1, parts + 1)
    top = [a + along * long * q + side * wave * math.sin(5.5 * q + 0.4) * (0.3 + q) - (0, 0, 0.10 * high * math.sin(4 * q)) for q in t]
    for i in range(parts):
        h, g = (high * (1 - (0.75 * q if tail else 0)) for q in (t[i], t[i + 1]))
        d, e = (np.array((0, 0, (high - w) / 2 if tail else 0)) for w in (h, g))
        b.quad([top[i] - d - (0, 0, h), top[i + 1] - e - (0, 0, g), top[i + 1] - e, top[i] - d], colors[i * len(colors) // parts % len(colors)], rough=0.8, shade=1.0)


def banner(b, x, y, z, w, h, colors=(TEAL, TEAL, CREAM)):
    """Hangs down in front of a wall, with a swallow tail, like the ones on the big bridge"""
    b.bar((x - w * 0.62, y, z), (x + w * 0.62, y, z), 0.25, IRON, 5, metal=1.0, rough=0.4)
    for j in range(5):
        lo, hi, v = z - h * (j + 1) / 5, z - h * j / 5, h * 0.12 if j == 4 else 0
        for s in (-1, 1):
            b.add([(x, y - 0.05, lo + v), (x + s * w / 2, y - 0.12, lo), (x + s * w / 2, y - 0.12, hi), (x, y - 0.05, hi)], np.tile((0, -1, 0.1), (4, 1)), [(0, 1, 2), (0, 2, 3)], colors[j % len(colors)], rough=0.8, shade=1.0)


def rope(b, a, c, sag=1.0, r=0.14, n=6, color=ROPE):
    a, c = np.asarray(a, float), np.asarray(c, float)
    tube(b, [a + (c - a) * t - (0, 0, sag * 4 * t * (1 - t)) for t in np.linspace(0, 1, n + 1)], r, color, 4, False, pattern=3, rough=0.9)


def lantern(b, x, y, z, big=0.8):
    P.lantern(b, (x, y, z), big)
    b.bar((x, y, z + 3.4 * big), (x, y, z + 4.3 * big), 0.09 * big, IRON, 4, metal=1.0)


def lamp_post(b, x, y, h=11.0, side=1, big=0.9, z=0.0):
    log(b, (x, y, z - 0.3), (x + 0.2 * side, y, z + h), 0.45, WOOD * 0.9, 6)
    log(b, (x, y, z + h * 0.93), (x + 2.6 * side, y, z + h * 0.97), 0.28, WOOD, 5)
    lantern(b, x + 2.3 * side, y, z + h * 0.97 - 4.4 * big, big)


def rails(b, a, c, wide=4.2, ties=8):
    """Rails of a mine from a to c (x, y)"""
    a, c = np.array((*a, 0.0)), np.array((*c, 0.0))
    d = (c - a) / np.linalg.norm(c - a)
    n, turn = np.array((-d[1], d[0], 0)), math.atan2(d[1], d[0])
    for q in np.linspace(0.04, 0.96, ties):
        b.box(a + (c - a) * q + (0, 0, 0.1), (1.2, wide * 1.55, 0.6), WOOD * b.rng.uniform(0.7, 1.4), turn + b.rng.uniform(-0.05, 0.05), pattern=3, rough=0.9)
    for s in (-1, 1):
        b.box((a + c) / 2 + n * s * wide / 2 + (0, 0, 0.6), (np.linalg.norm(c - a), 0.42, 0.7), (0.30, 0.22, 0.17), turn, metal=0.7, rough=0.4)


def cart(b, x, y, turn=0.0, load="ore", tone=RUST, z=0.0):
    """A mine cart, about 7 cm long, that runs along x"""
    with b.put(x, y, z + 1.3, turn):
        for u in (-2.0, 2.0):
            for v in (-2.1, 2.1):
                b.bar((u, v - 0.25, 1.0), (u, v + 0.25, 1.0), 1.05, IRON * 1.4, 10, metal=0.8, rough=0.45)
                fan(b, [(u + 1.05 * math.cos(q), v + math.copysign(0.26, v), 1.0 + 1.05 * math.sin(q)) for q in np.linspace(0, TAU, 9)[:-1]], (0.16, 0.12, 0.10), (0, math.copysign(1, v), 0), metal=0.6, rough=0.5)
        b.box((0, 0, 1.0), (6.0, 2.6, 0.6), WOOD * 0.7, pattern=3)
        b.box((0, 0, 1.5), (5.2, 3.5, 3.4), tone, taper=1.32, top=(0.02, 0.015, 0.012), pattern=3, rough=0.6, metal=0.2)
        for v in (-1, 1):
            b.box((0, v * 2.33, 4.5), (7.1, 0.45, 0.6), IRON * 2.2, metal=0.8, rough=0.4)
            b.box((v * 3.4, 0, 4.5), (0.45, 4.7, 0.6), IRON * 2.2, metal=0.8, rough=0.4)
        for _ in range(8 if load else 0):
            p = b.rng.uniform(-1, 1, 2) * (2.4, 1.3)
            if load == "gold":
                rock(b, *p, b.rng.uniform(0.8, 1.3), 1.0, 4.9 + 0.5 * b.rng.random(), n=6, color=(0.62, 0.34, 0.05))
            else:
                rock(b, *p, b.rng.uniform(0.9, 1.4), 1.3, 4.8 + 0.6 * b.rng.random(), n=6)


def pick(b, big=1.0):
    """A pickaxe that stands on its head's tip side: handle along z"""
    log(b, (0, 0, 0), (0, 0, 7.2 * big), 0.27 * big, WOOD * 1.6, 6)
    t = np.linspace(-1, 1, 7)
    tube(b, [(2.7 * big * q, 0, (6.6 - 1.0 * q * q) * big) for q in t], [0.04 * big, 0.22 * big, 0.32 * big, 0.42 * big, 0.32 * big, 0.22 * big, 0.04 * big], (0.30, 0.28, 0.27), 5, metal=0.9, rough=0.35)


# ---- row 0: small things at the edge of the paper
def glow_stones(b):
    patch(b, 5.2, 4.2, 0.25, lambda x, y, t: code(0.3, -9 + 19 * t), n=22, rings=4, pattern=30, id=0)
    for x, y, s in ((-2.6, 0.6, 1.9), (1.9, 1.3, 2.4), (0.2, -2.0, 1.25), (3.6, -1.4, 1.0)):
        with b.put(x, y, s * 0.35, b.rng.uniform(0, 6)):
            n = 10
            t = np.repeat(np.linspace(-1, 1, n // 2 + 1), n + 1)
            b.ball((0, 0, 0), s, code(0.25, 1.5 + 9 * (t + 0.7)), n, squash=0.8, bumps=0.3, pattern=30, id=0, rough=0.8, shade=0.9)


def boulders(b):
    for x, y, s, c in ((-1.8, 0.4, 2.8, 1.5), (2.3, 1.0, 2.0, 2.1), (1.0, -2.0, 1.2, 1.1), (4.0, -0.9, 0.8, 1.8)):
        rock(b, x, y, s, c, n=10)
    tuft(b, 0.6, 1.9, 3.6, 9)
    tuft(b, 3.4, -1.9, 1.8, 7)


def lantern_stake(b):
    log(b, (-1.2, 0, -0.3), (-0.7, 0.1, 8.0), 0.42, WOOD * 1.3, 7)
    log(b, (-0.85, 0, 7.2), (1.9, -0.1, 7.6), 0.25, WOOD * 1.4, 6)
    log(b, (-0.9, 0, 5.4), (0.7, 0, 7.3), 0.18, WOOD * 1.2, 5)
    lantern(b, 1.6, -0.1, 4.0, 0.82)
    for x, y, s in ((-2.0, 0.6, 1.0), (-1.6, -1.0, 0.8), (-0.3, 0.8, 0.9)):
        rock(b, x, y, s, 1.6)
    rope(b, (-1.35, -0.4, 5.6), (-0.4, -0.45, 5.2), 0.6, 0.12, 4)


def tools(b):
    rock(b, 0.6, 0.9, 2.9, 1.4, n=12)
    rock(b, 3.4, -0.6, 1.2, 1.0)
    with b.put(-2.2, -1.6, 0, 0.35, -0.42):
        pick(b, 1.05)
    with b.put(1.9, -2.3, 0.2, -0.5, -0.50, 0.12):                             # a spade beside it
        log(b, (0, 0, 2.0), (0, 0, 7.4), 0.22, WOOD * 1.7, 6)
        log(b, (-0.8, 0, 7.4), (0.8, 0, 7.4), 0.22, WOOD * 1.2, 5)
        cut(b, [(-0.95, 2.6), (-0.95, 0.9), (0, -0.2), (0.95, 0.9), (0.95, 2.6)], -0.1, 0.1, (0.34, 0.32, 0.31), metal=0.9, rough=0.35)


def supplies(b):
    crate(b, -2.2, 0.6, 0, 3.8, 0.12)
    crate(b, 2.1, 1.0, 0, 3.0, -0.3, 1.35)
    crate(b, -1.7, 0.6, 3.8, 2.6, 0.5, 1.15)
    for i in range(3):
        b.lathe((1.6, -2.2, 0.35 + 0.42 * i), [(1.5, -0.22), (1.75, 0), (1.5, 0.22), (1.15, 0.22), (0.95, 0), (1.15, -0.22), (1.5, -0.22)], ROPE * (0.9 + 0.1 * i), 12, pattern=3, rough=0.95)


def dry_grass(b):
    for x, y, h, n in ((0, 0.4, 6.8, 20), (-2.6, -0.6, 4.3, 14), (2.7, -0.2, 5.0, 14), (0.9, -2.0, 2.8, 11)):
        tuft(b, x, y, h, n)
    for i in range(6):                                                         # ears on long stalks
        a, h = b.rng.uniform(0, TAU), b.rng.uniform(5.5, 7.8)
        p, q = np.array((0.3 * math.cos(a), 0.4, 0)), np.array((1.9 * math.cos(a), 0.4 + 1.6 * math.sin(a), h))
        log(b, p, q, 0.06, DRY * 1.1, 4, cap=False)
        tube(b, [q, q + (q - p) * (0.03, 0.03, 0.09), q + (q - p) * (0.08, 0.08, 0.18)], [0.08, 0.30, 0.03], RUST * 1.5, 5, False, rough=0.9)
    rock(b, 4.0, -1.8, 0.9, 1.6)


def warning_post(b):
    with b.put(0, 0, 0, 0.12, 0, 0.05, 0.335):
        P.warning(b, math.pi / 2, 0.0, 0)
    rock(b, -2.2, 0.4, 0.9, 1.5)
    rock(b, 2.1, 0.5, 0.7, 1.2)
    tuft(b, 2.6, -0.2, 2.0, 7)


def egg_nest(b):
    r = b.rng
    b.lathe((0, 0, 0), [(4.0, -0.1), (4.4, 0.8), (3.7, 1.7), (2.7, 1.2), (1.6, 0.5), (0, 0.4)], (0.17, 0.10, 0.045), 14, pattern=3, rough=0.95)
    for i in range(23):
        a = i * TAU / 23 + r.uniform(-0.1, 0.1)
        q, w, z = r.uniform(3.4, 4.3), r.uniform(0.35, 0.7) * r.choice((-1, 1)), r.uniform(0.7, 1.8)
        log(b, (q * math.cos(a), q * math.sin(a), z), ((q + r.uniform(-0.4, 0.7)) * math.cos(a + w), (q + 0.3) * math.sin(a + w), z + r.uniform(-0.4, 0.7)), 0.17, WOOD * r.uniform(0.8, 2.0), 4, cap=False)
    for x, y, t, c in ((-1.3, 0.4, 0.2, CREAM), (1.2, 0.7, -0.25, (0.66, 0.70, 0.55)), (0.1, -1.1, 0.12, (0.80, 0.62, 0.42))):
        with b.put(x, y, 0.5, 0, 0.15, t):
            b.lathe((0, 0, 0), [(0, 0), (0.75, 0.25), (1.18, 1.05), (1.10, 1.9), (0.62, 2.8), (0, 3.15)], np.asarray(c), 11, rough=0.45, coat=0.3)
            for _ in range(5):
                a, z = r.uniform(0, TAU), r.uniform(0.9, 2.2)
                b.ball((1.06 * math.cos(a), 1.06 * math.sin(a), z), 0.17, WOOD * 1.3, 4, squash=1.3)


def cairn(b):
    z = 0.0
    for s, h, c in ((3.1, 1.7, 1.5), (2.3, 1.5, 2.3), (2.5, 1.2, 1.2), (1.6, 1.3, 2.0), (1.2, 1.0, 1.4), (0.65, 0.9, 2.6)):
        with b.put(b.rng.uniform(-0.25, 0.25), b.rng.uniform(-0.2, 0.2), z + h * 0.45, b.rng.uniform(0, 6)):
            b.ball((0, 0, 0), s, ASH * c, 10, squash=h / s * 0.58, bumps=0.16, pattern=22, rough=0.9)
        z += h * 0.93
    rock(b, 3.4, -0.7, 0.8, 1.8)
    tuft(b, -2.9, 0.9, 2.2, 7)


def ore_bucket(b):
    b.lathe((-0.8, 0, 0), [(1.75, 0), (2.4, 4.0), (2.2, 4.0), (2.0, 3.0), (0, 3.0)], WOOD * 1.4, 12, smooth=False, pattern=3, rough=0.8)
    for z, r in ((0.7, 1.90), (3.1, 2.30)):
        b.lathe((-0.8, 0, z), [(r, 0), (r + 0.09, 0.5)], IRON * 2, 12, metal=1.0, rough=0.4)
    tube(b, [(-0.8 + 2.4 * math.cos(q), -0.5 * math.sin(q), 3.8 + 2.5 * math.sin(q)) for q in np.linspace(0, math.pi, 9)], 0.13, IRON * 2, 5, metal=1.0, rough=0.4)
    for _ in range(4):
        rock(b, -0.8 + b.rng.uniform(-1.1, 1.1), b.rng.uniform(-1, 1), 1.0, 1.4, 3.6, n=6)
    for p, h, r, c, l in (((-1.2, -0.4, 3.4), 2.6, 0.55, MUSTARD, (-0.3, -0.1)), ((-0.1, 0.1, 3.5), 2.2, 0.5, (0.10, 0.50, 0.52), (0.3, -0.1)), ((3.0, -0.6, 0), 1.8, 0.5, (0.10, 0.50, 0.52), (0.4, 0)), ((2.3, -1.1, 0), 1.2, 0.4, MUSTARD, (-0.3, -0.2))):
        gem(b, p, h, r, c, l)
    rock(b, 2.7, 0.3, 1.1, 1.3)


def horned_skull(b):
    with b.put(0, 0.3, 0.9, 0.25, 0.10):
        X = [(0, 2.4, 1.2), (0, 1.5, 1.6), (0, 0.2, 1.5), (0, -1.6, 0.9), (0, -3.2, 0.4), (0, -3.9, 0.2)]
        tube(b, X, [0.6, 1.7, 1.75, 1.05, 0.95, 0.45], BONE, 10, pattern=3, rough=0.8)
        for s in (-1, 1):
            b.ball((s * 1.22, -0.55, 1.95), 0.62, BLACK, 8)
            b.ball((s * 0.42, -3.55, 0.75), 0.24, BLACK, 6)
            t = np.linspace(0, 1, 8)
            tube(b, [(s * (1.1 + 3.9 * math.sin(1.9 * q)), 1.1 + 0.6 * q, 2.2 + 4.2 * q ** 1.6) for q in t], 0.62 * (1 - t) + 0.03, BONE * (0.55, 0.45, 0.36), 7, pattern=3, rough=0.6)
            b.lathe((s * 1.1, 1.1, 1.9), [(0.8, 0), (0.7, 0.5)], BONE * 0.8, 8)
        for i in range(5):
            for s in (-1, 1):
                b.box((s * 0.72, -1.5 - 0.42 * i, -0.65), (0.24, 0.3, 0.85), BONE * 1.1)
    sandy(b, 5.0, 3.6, 0.35, n=20, rings=2)


def helmet(b):
    rock(b, 0, 0.5, 3.0, 1.3, flat=0.5, n=12)
    with b.put(-0.2, 0.2, 1.9, 0.3, 0.16):
        b.lathe((0, 0, 0), [(2.5, 0.0), (2.15, 0.12), (2.05, 0.7), (1.7, 1.65), (0.95, 2.25), (0, 2.4)], MUSTARD, 14, rough=0.3, coat=0.8)
        b.ball((0, -0.9, 0.12), 1.55, MUSTARD * 0.95, 10, squash=0.10, rough=0.3)
        tube(b, [(0, 2.05 * math.cos(q), 0.45 + 2.0 * math.sin(q)) for q in np.linspace(0, math.pi, 9)], 0.22, MUSTARD * 1.12, 5, rough=0.3, coat=0.8)
        b.bar((0, -1.75, 1.3), (0, -2.35, 1.2), 0.62, IRON * 2.5, 10, metal=1.0, rough=0.3)
        fan(b, [(0.5 * math.cos(q), -2.36, 1.2 + 0.5 * math.sin(q)) for q in np.linspace(0, TAU, 11)[:-1]], (4.2, 3.4, 1.9), (0, -1, 0), pattern=255)
    with b.put(3.2, -1.2, 0, -0.4):                                             # a bottle for water
        b.lathe((0, 0, 0), [(0.95, 0), (1.0, 0.2), (1.0, 2.4), (0.45, 3.0), (0.4, 3.5), (0, 3.55)], TEAL * 1.4, 10, rough=0.35, coat=0.5)
        b.lathe((0, 0, 3.4), [(0.5, 0), (0.5, 0.5), (0, 0.52)], IRON * 3, 8, metal=1.0, rough=0.3)


def lizard(b):
    rock(b, 0.2, 0.4, 3.9, 1.7, flat=0.30, n=12)
    with b.put(0.2, 0.0, 1.62, 1.25, 0.0, 0.0, 1.2):
        t = np.linspace(0, 1, 11)
        way = [(1.3 * math.sin(4.6 * q + 0.4), 4.2 * q - 2.1, 0.15 + 0.25 * math.sin(2.6 * q) - 1.0 * max(q - 0.72, 0) * 4) for q in t]
        tube(b, way, [0.12, 0.42, 0.50, 0.36, 0.55, 0.62, 0.50, 0.32, 0.22, 0.13, 0.03], np.repeat([(0.80, 0.30, 0.03) if i % 2 else (0.10, 0.05, 0.03) for i in range(11)], 8, 0), 7, False, rough=0.5, coat=0.3)
        for i, s in ((3, -1), (3, 1), (6, -1), (6, 1)):
            p = np.array(way[i])
            k = p + (s * 0.95, -0.35 if i == 3 else 0.35, 0.18)
            log(b, p, k, 0.17, (0.60, 0.22, 0.03), 5)
            log(b, k, k + (s * 0.35, -0.45, -0.45), 0.13, (0.60, 0.22, 0.03), 5, 0.2)
        for s in (-1, 1):
            b.ball(np.array(way[1]) + (s * 0.28, 0.1, 0.34), 0.15, BLACK, 6, rough=0.1, coat=1.0)
    tuft(b, -3.6, -0.6, 2.4, 8)


def camp_fire(b):
    for i in range(9):
        a = i * TAU / 9
        rock(b, 3.3 * math.cos(a), 3.0 * math.sin(a), 0.92, 1.6, n=6)
    b.lathe((0, 0, 0), [(3.0, 0.1), (0, 0.5)], (0.02, 0.016, 0.014), 12, pattern=22)
    for i in range(4):
        a = i * math.pi / 4 + 0.3
        log(b, (2.1 * math.cos(a), 2.1 * math.sin(a), 0.3), (-1.5 * math.cos(a), -1.5 * math.sin(a), 1.3), 0.34, (0.07, 0.04, 0.025), 6)
    fire(b, (0, 0, 0.7), 1.25, 5)
    for s in (-1, 1):
        log(b, (s * 3.9, 0.3, -0.2), (s * 3.7, 0.3, 7.0), 0.22, WOOD * 1.4, 5)
    log(b, (-4.2, 0.3, 6.8), (4.2, 0.3, 6.8), 0.2, WOOD * 1.6, 5)
    b.lathe((0, 0.3, 3.9), [(0.7, 0), (1.15, 0.5), (1.1, 1.2), (0.6, 1.6), (0, 1.75)], (0.13, 0.11, 0.10), 10, metal=0.7, rough=0.45)
    b.bar((0, 0.3, 5.5), (0, 0.3, 6.8), 0.07, IRON, 4)


def fern(b):
    """The first green in the ash"""
    patch(b, 4.4, 3.8, 0.5, (0.07, 0.052, 0.042), n=18, rings=2)
    for i in range(10):
        a, l = i * TAU / 10 + b.rng.uniform(-0.2, 0.2), b.rng.uniform(4.2, 5.6)
        d, n = np.array((math.cos(a), math.sin(a), 0)), np.array((-math.sin(a), math.cos(a), 0))
        w = [d * l * t + (0, 0, 0.4 + l * (1.35 * t - 1.05 * t * t)) for t in np.linspace(0, 1, 7)]
        for j in range(6):
            q, c = 0.30 * l * math.sin(math.pi * (0.18 + 0.78 * j / 6)), np.array((0.13, 0.30, 0.05)) * b.rng.uniform(0.75, 1.4)
            for s in (-1, 1):
                b.add([w[j], w[j + 1], w[j] + (w[j + 1] - w[j]) * 1.5 + n * s * q - (0, 0, 0.12 * q), w[j] + (w[j + 1] - w[j]) * 0.8 + n * s * q - (0, 0, 0.12 * q)], np.tile((0, 0, 1.0), (4, 1)) + d * 0.3, [(0, 1, 2), (0, 2, 3)], c, pattern=21, rough=0.6, shade=0.95)
    for x, y in ((3.0, -1.4), (-2.9, 1.2)):
        rock(b, x, y, 0.8, 1.5)


# ---- row 1: little scenes, 8 to 24 cm high
def ore_train(b):
    sandy(b, 21, 7.5, 0.35, 0.75)
    rails(b, (-20.5, 0), (20.5, 0), ties=11)
    cart(b, -9.5, 0, 0, "gold", TEAL * 1.1)
    cart(b, 0.2, 0, 0, "ore", RUST * 1.2)
    log(b, (-5.4, 0, 3.0), (-3.8, 0, 3.0), 0.25, IRON * 2, 5, metal=1.0)
    man(b, 9.0, -0.4, 0.4, 1.5, MUSTARD, hat="helm", arms=(0.95, 0.95), big=1.25)
    log(b, (4.0, 0, 5.0), (7.2, 0, 5.3), 0.22, IRON * 3, 5, metal=1.0)
    lamp_post(b, 15.5, 4.2, 14.0, -1, 1.1)
    for x, y, s in ((13.5, -4.8, 1.6), (16.0, -4.0, 1.1), (-17.0, 4.5, 2.0), (-14.2, -5.3, 1.1), (5.5, 5.2, 1.4)):
        rock(b, x, y, s, 1.5)
    tuft(b, 18.2, -2.4, 3.6, 9)


def burnt_trees(b):
    r = b.rng
    patch(b, 17, 9.5, 0.6, lambda x, y, t: code(0.12, 9 + 20 * t + 14 * (P.cloud(x / 6, y / 6, 4, 3) - 0.5)), pattern=30, id=0)

    def grow(p, d, l, w, deep):
        way, rad = [p], [w]
        for i in range(3):
            d = d + r.normal(size=3) * 0.20 + (0, 0, 0.06)
            d /= np.linalg.norm(d)
            way.append(way[-1] + d * l / 3)
            rad.append(w * (1 - 0.15 * (i + 1)))
        n = 7 if deep == 0 else 4
        hot = np.array([(1.9, 0.34, 0.03) if deep == 0 and k == 0 else (0.052, 0.042, 0.040) for k in range(4)])
        tube(b, way, rad, np.repeat(np.clip(hot, 0, 0.85), n + 1, 0), n, deep == 0, pattern=3, rough=0.95)
        for _ in range((3, 2, 1, 0)[deep]):
            e = d + r.normal(size=3) * (0.75, 0.55, 0.30)
            grow(way[r.integers(2, 4)], e / np.linalg.norm(e), l * r.uniform(0.55, 0.75), rad[-1] * 0.68, deep + 1)
    for x, y, h, w in ((-8.0, 1.0, 10.8, 1.15), (3.5, 2.5, 9.5, 1.0), (11.5, -0.5, 7.0, 0.75)):
        for k in range(5):
            a = k * TAU / 5 + 0.4
            log(b, (x, y, 1.6), (x + 2.6 * w * math.cos(a), y + 2.6 * w * math.sin(a), -0.1), w * 0.5, (0.05, 0.04, 0.04), 5, 0.1, cap=False)
        grow(np.array((x, y, 0.0)), np.array((r.uniform(-0.12, 0.12), 0, 1.0)), h, w, 0)
    log(b, (-3.0, -4.5, 0.9), (6.0, -5.5, 0.8), 1.0, (0.055, 0.045, 0.043), 8, 0.75)
    for x, y in ((-11.5, -3.6), (7.8, 4.6), (13.5, 3.0)):
        rock(b, x, y, 1.5, 0.9)


def fire_bowls(b):
    for i in range(3):
        for j in range(5):
            b.box((-8 + 4 * j + b.rng.uniform(-0.2, 0.2), -3.6 + 3.6 * i, 0), (3.8, 3.4, 0.55 + b.rng.uniform(-0.12, 0.15)), STONE * b.rng.uniform(0.7, 1.15), b.rng.uniform(-0.04, 0.04), pattern=4, rough=0.9)
    for s, h in ((-1, 11.0), (1, 11.0)):
        x = 6.8 * s
        b.box((x, 0.8, 0.4), (5.0, 5.0, 1.4), STONE * 0.9, pattern=4)
        b.box((x, 0.8, 1.8), (3.6, 3.6, h - 3.4), STONE * 1.15, taper=0.78, pattern=4)
        for z in (3.6, 6.6):
            b.box((x, 0.8, z), (3.62 - 0.05 * z, 3.62 - 0.05 * z, 0.5), STONE * 0.6, pattern=4)
        b.lathe((x, 0.8, h - 1.6), [(1.3, 0), (1.5, 0.4), (3.1, 1.6), (3.4, 2.5), (3.0, 2.5), (2.4, 1.9), (0, 1.7)], (0.30, 0.13, 0.05), 14, metal=0.8, rough=0.4)
        fire(b, (x, 0.8, h + 0.3), 2.9 if s < 0 else 2.6, 6)
        banner(b, x, -1.25, h - 2.0, 2.4, 6.4, (TEAL, CREAM, TEAL) if s < 0 else (CREAM, TEAL, CREAM))
    b.box((0, 2.2, 0.5), (7.0, 2.6, 2.0), STONE * 0.8, pattern=4)                       # an old altar with a shell of a bowl
    b.box((0, 2.2, 2.5), (8.0, 3.2, 0.8), STONE * 1.3, bottom=True, pattern=4)
    b.lathe((0, 2.2, 3.3), [(0.8, 0), (0.6, 0.6), (1.7, 1.6), (1.9, 2.2), (1.5, 2.1), (0, 1.5)], TEAL * 1.5, 12, rough=0.35, coat=0.5)
    man(b, 0, -2.6, 0.55, math.pi, CREAM * 0.8, hat=None, arms=(1.3, 1.3))


def old_bones(b):
    """The skeleton of a very big animal, half in the sand"""
    sandy(b, 22, 9.5, lambda x, y, t: 1.5 * (1 - t ** 2) + 0.3 * P.noise(x / 3, y / 3) * (1 - t), 1.15, rings=3)
    x = np.linspace(-20.5, 10, 17)
    spine = np.stack([x, 0.8 + 0.7 * np.sin(x / 7), 1.0 + 9.6 * np.exp(-((x + 1) / 9.5) ** 2) + 3.2 * P.step(4, 10, x)], 1)
    tube(b, spine, 0.35 + 0.65 * np.exp(-((x + 1) / 10) ** 2), BONE * 0.85, 6, pattern=3, rough=0.85)
    for i in range(1, 17):
        p = spine[i]
        h = 0.7 + 1.9 * math.exp(-((p[0] + 1) / 8) ** 2)
        cut(b, [(p[0] - 0.42, p[2]), (p[0] + 0.42, p[2]), (p[0] - 0.05, p[2] + h + 0.7), (p[0] - 0.55, p[2] + h + 0.6)], p[1] - 0.18, p[1] + 0.18, BONE, pattern=3, rough=0.85)
    for i in range(4, 13):
        p, k = spine[i], math.exp(-((spine[i][0] + 1) / 9) ** 2)
        for s in (-1, 1):
            if (i, s) == (10, -1):
                continue
            t = np.linspace(0, 1, 5)
            w = 5.6 * k + 1.0
            tube(b, [(p[0] + 1.2 * q, p[1] + s * w * math.sin(2.35 * q), p[2] - (p[2] + 0.2) * (1 - math.cos(1.62 * q)) / 1.05) for q in t], 0.52 - 0.32 * t, BONE * b.rng.uniform(0.85, 1.12), 4, False, pattern=3, rough=0.8)
    with b.put(14.6, 0.3, 4.6, 0.30, 0, 0.22, 1.0):                             # the skull, turned a little to the paper
        L = np.array([(-3.4, 0, 1.0), (-2.2, 0, 1.5), (0, 0, 1.4), (2.6, 0, 0.7), (4.8, 0, 0.2), (5.9, 0, -0.1)])
        tube(b, L, [1.0, 2.35, 2.45, 1.75, 1.35, 0.5], BONE * 1.1, 10, pattern=3, rough=0.8)
        tube(b, [(-2.2, 0, -1.6), (0.5, 0, -2.6), (3.2, 0, -2.4), (5.2, 0, -1.7)], [0.7, 1.05, 0.9, 0.35], BONE * 0.92, 8, pattern=3, rough=0.8)
        for s in (-1, 1):
            b.ball((-0.5, s * 1.95, 1.9), 0.85, BLACK, 8)
            b.ball((4.6, s * 0.85, 0.85), 0.36, BLACK, 6)
            for i in range(5):
                q = 0.8 + 0.85 * i
                b.cone((q, s * (1.42 - 0.13 * i), -1.75), 0.27, 1.3, CREAM * 1.1, 4)
                b.cone((q + 0.3, s * (1.35 - 0.13 * i), -0.4), 0.27, -1.2, CREAM * 1.1, 4)
            tube(b, [(-1.7, s * 1.2, 3.2), (-2.6, s * 1.9, 4.8), (-4.4, s * 2.3, 5.8)], [0.75, 0.5, 0.05], BONE * 0.7, 6, False, pattern=3)
    man(b, 7.0, -6.6, 0.6, 2.5, TEAL * 1.5, arms=(1.0, 1.5))
    tuft(b, -14, -4.5, 3.0, 8)


def rope_way(b):
    """A short hanging bridge between two stumps of rock"""
    for s in (-1, 1):
        crag(b, 15.6 * s, 0.5, 5.6, 5.6, 9.5 if s < 0 else 10.8, 0.72, 12, 7, 0.45)
        crag(b, 17.5 * s, -3.5, 3.0, 2.6, 5.2, 0.6, 9, 5, 0.2)
    a, c = np.array((-12.0, 0.4, 9.2)), np.array((12.0, 0.4, 10.2))
    at = lambda t, y, z: a + (c - a) * t + (0, y, z - 4 * 3.0 * t * (1 - t))
    for i in range(17):
        if i not in (6, 11):
            p = at((i + 0.5) / 17, 0, 0)
            b.box(p - (0, 0, 0.2), (1.15, 4.2, 0.35), WOOD * b.rng.uniform(0.9, 1.9), b.rng.uniform(-0.06, 0.06), bottom=True, pattern=3, rough=0.9)
    for y in (-2, 2):
        for z in (0.0, 3.2):
            tube(b, [at(t, y, z) for t in np.linspace(-0.05, 1.05, 12)], 0.16, ROPE, 4, False, pattern=3)
        for i in range(1, 9):
            b.bar(at(i / 9, y, 0), at(i / 9, y, 3.2), 0.09, ROPE, 4, pattern=3)
        for t in (-0.05, 1.05):
            p = at(t, y, 0)
            log(b, p - (0, 0, 2.0), p + (0, 0, 4.4), 0.42, WOOD * 1.1, 6)
    lantern(b, *(at(-0.05, -2.0, 0) + (0, -0.7, 0.8)), 0.8)
    cloth(b, at(1.05, 2, 4.4) + (0, 0, 2.6), (1, 0.2, 0), 4.5, 1.8, (RUST * 1.8, CREAM), 0.4, 5)
    log(b, at(1.05, 2, 4.0), at(1.05, 2, 7.2), 0.18, WOOD, 5)
    man(b, -4.2, 0.4, 7.3, 1.5, MUSTARD, hat="brim", arms=(0.5, 1.0))
    patch(b, 9.5, 5.0, 0.3, lambda x, y, t: code(0.2, -9 + 40 * t ** 1.6), rings=5, pattern=30, id=0)


def crystal_rock(b):
    ground(b, 13, 9.5, 0.5, 0.3)
    crag(b, -5.5, 2.5, 6.0, 5.0, 11.5, 0.55, 14, 7, 0.15, lean=(-0.12, 0))
    crag(b, 7.0, 2.5, 4.6, 4.0, 6.6, 0.6, 12, 6, 0.2, lean=(0.15, 0))
    cool, warm = np.array((0.08, 0.46, 0.52)), np.array((0.85, 0.40, 0.03))
    for x, y, z, h, r, lx, ly, c in ((0.4, 0.8, 0, 19.5, 2.0, 0.03, -0.03, cool), (3.4, 0.2, 0, 14.0, 1.6, 0.26, -0.10, cool * 1.3), (-2.4, -0.8, 0, 12.8, 1.45, -0.24, -0.12, cool * 0.85), (1.6, -2.6, 0, 8.6, 1.15, 0.12, -0.35, cool * 1.6), (5.8, -1.6, 0, 7.4, 1.0, 0.45, -0.2, cool), (-4.8, -2.6, 0, 6.8, 0.95, -0.35, -0.28, cool * 1.5), (-0.9, -3.8, 0, 4.4, 0.7, -0.1, -0.4, cool * 1.3), (-8.0, -3.6, 0, 5.2, 0.85, -0.25, -0.15, warm), (-9.4, -2.6, 0, 3.6, 0.7, -0.45, 0, warm * 1.1), (-7.2, -4.7, 0, 2.8, 0.55, 0.1, -0.35, warm), (8.8, -3.0, 0, 3.4, 0.6, 0.3, -0.2, warm)):
        gem(b, (x, y, z), h, r, c, (lx, ly), b.rng.uniform(0, 1))
    for x, y, s in ((3.6, -4.8, 1.2), (-3.2, -5.2, 0.9), (9.8, 0.2, 1.4)):
        rock(b, x, y, s, 1.0)


def camp(b):
    """Tents of explorers around a fire"""
    sandy(b, 21, 11.5, 0.4, 0.95)
    with b.put(-10.5, 3.0, 0.3, 0.30):                                           # a tent with a ridge
        w, h, d = 5.4, 9.2, 5.6
        for s in (-1, 1):
            for j in range(4):
                X = np.array([[(s * w * (1 - t) ** 0.88 * (1.12 if t == 0 else 1), y, h * t - 0.35 * math.sin(math.pi * t) + (0.35 if abs(y) > d - 0.1 else 0) * t) for t in np.linspace(0, 1, 5)] for y in np.linspace(-d + j * d / 2, -d + (j + 1) * d / 2, 2)])
                sheet(b, X, CREAM * (0.92 if j % 2 else 0.80) if j % 2 else MUSTARD * 0.95, (s, 0, 0.6), rough=0.9)
        fan(b, [(-w * 0.94, d * 0.96, 0), (w * 0.94, d * 0.96, 0), (0, d * 0.96, h)], CREAM * 0.7, (0, 1, 0))
        fan(b, [(-w * 0.92, -d * 0.90, 0), (w * 0.92, -d * 0.90, 0), (0, -d * 0.90, h * 0.98)], (0.10, 0.055, 0.03), (0, -1, 0))
        for s in (-1, 1):                                                       # the two halves of its door, one tied back
            b.add([(s * w, -d, 0), (s * (0.4 if s < 0 else 2.6), -d - 0.4, 0), (0, -d, h)], np.tile((0, -1, 0.1), (3, 1)), [(0, 1, 2)], MUSTARD * 0.8, rough=0.9)
            log(b, (0, s * (d + 0.1), 0), (0, s * (d + 0.1), h + 0.8), 0.2, WOOD * 1.3, 5)
            rope(b, (0, -d - 0.2, h), (s * 6.0, -d - 3.0, 0), 0, 0.07, 1)
    with b.put(10.8, 3.6, 0.3, -0.35):                                           # and one like a dome
        n = 13
        a = np.linspace(0, math.pi, 7)
        for i in range(12):
            u = np.linspace(i, i + 1, 2) * TAU / 12
            X = np.array([[(6.3 * math.cos(q) * math.cos(t), 6.0 * math.sin(q) * math.cos(t), 6.8 * math.sin(t) ** 0.92) for q in u] for t in np.linspace(0.0, math.pi / 2, 6)])
            sheet(b, X, TEAL * 1.25 if i % 2 else CREAM * 0.85, (0, 0, 1), rough=0.75)
        cut(b, [(-1.9, 0), (1.9, 0), (1.7, 2.6), (0, 4.2), (-1.7, 2.6)], -6.35, -4.2, (0.05, 0.035, 0.025), TEAL * 0.8, rough=0.9)
        del n, a
    with b.put(1.0, -3.0, 0.3, big=0.72):
        for i in range(8):
            a = i * TAU / 8
            rock(b, 3.0 * math.cos(a), 2.8 * math.sin(a), 0.95, 1.5, n=6)
        for i in range(3):
            a = i * TAU / 6 + 0.3
            log(b, (2.0 * math.cos(a), 2.0 * math.sin(a), 0.3), (-1.5 * math.cos(a), -1.5 * math.sin(a), 1.3), 0.36, (0.07, 0.04, 0.025), 5)
        fire(b, (0, 0, 0.7), 1.7, 5)
    log(b, (-5.6, -5.4, 1.0), (-2.6, -6.6, 1.0), 0.75, WOOD * 0.9, 7)
    man(b, -4.1, -5.8, 1.45, 2.0, RUST * 1.5, sit=True, arms=(1.0, 1.0))
    man(b, 5.6, -3.4, 0.4, -1.3, TEAL * 1.6, arms=(0.3, 0.9))
    log(b, (1.2, 6.5, 0), (1.2, 6.5, 15.5), 0.24, WOOD * 1.3, 5)
    cloth(b, (1.2, 6.5, 15.2), (1, -0.2, 0), 6.0, 2.8, (RUST * 1.6, CREAM, RUST * 1.6), 0.5, 6)
    crate(b, 3.8, 5.6, 0.3, 2.8, 0.3)


def drill_machine(b):
    """A machine on tracks that drills into the rock"""
    ground(b, 15, 8.5, 0.5, 0.4)
    yellow, dark = MUSTARD * (1.05, 1.1, 1), IRON * 1.2
    for s in (-1, 1):
        q = [(x, z) for x, z in ((-7.2, 1.7), (-6.4, 0.7), (4.4, 0.7), (5.4, 1.7), (4.6, 3.1), (-6.4, 3.1))]
        cut(b, q, 2.9 * s - 1.1, 2.9 * s + 1.1, dark, rough=0.8)
        for x in (-5.6, -3.2, -0.8, 1.6, 3.8):
            b.bar((x, 2.9 * s - 1.3, 1.85), (x, 2.9 * s + 1.3, 1.85), 0.85, IRON * 3, 9, metal=0.6, rough=0.5)
            for t in (-1, 1):
                fan(b, [(x + 0.85 * math.cos(u), 2.9 * s + 1.31 * t, 1.85 + 0.85 * math.sin(u)) for u in np.linspace(0, TAU, 9)[:-1]], yellow * 0.8, (0, t, 0), rough=0.5)
    b.box((-1.0, 0, 3.1), (11.5, 6.4, 1.0), dark, rough=0.6)
    b.box((-3.9, 0.9, 4.1), (6.0, 4.6, 3.9), yellow, taper=0.94, rough=0.4, coat=0.5)
    for i in range(4):
        b.box((-5.8 + 1.2 * i, -1.42, 5.0), (0.5, 0.12, 2.0), BLACK)
    b.cylinder((-5.6, 1.8, 7.9), 0.45, 3.2, dark, 8, metal=0.8)
    b.box((1.7, 0.6, 4.1), (3.6, 4.4, 5.6), yellow * 0.95, taper=0.9, rough=0.4, coat=0.5)
    for q in ((1.7, -1.62, 6.0, 2.6, 0.1), ):
        b.box(q[:3], (q[3], q[4], 2.6), (0.03, 0.045, 0.05), rough=0.08, coat=1.0)
    b.box((1.7, 0.6, 9.7), (4.0, 4.8, 0.45), dark)
    b.box((3.3, 0.6, 6.2), (0.3, 3.2, 2.4), (0.03, 0.045, 0.05), rough=0.08, coat=1.0)
    for x, y in ((6.6, -1.2), (6.6, 1.2)):                                       # the mast
        for u in (-0.6, 0.6):
            log(b, (x + u, y, 1.6), (x + u, y, 22.5), 0.24, RUST * 1.5, 5, pattern=0)
    for i in range(9):
        z = 2.4 + 2.3 * i
        for y in (-1.2, 1.2):
            b.bar((6.0, y, z), (7.2, y, z + 2.3), 0.13, RUST * 1.7, 4)
        b.bar((6.0 if i % 2 else 7.2, -1.2, z), (6.0 if i % 2 else 7.2, 1.2, z + 2.3), 0.13, RUST * 1.7, 4)
    b.box((6.6, 0, 22.3), (2.4, 3.6, 0.9), yellow, rough=0.4)
    b.box((6.6, 0, 13.0), (1.9, 2.0, 3.0), yellow, rough=0.4)
    t = np.linspace(0, 1, 22)
    b.bar((6.6, 0, 0.8), (6.6, 0, 13.0), 0.34, IRON * 4, 7, metal=1.0, rough=0.3)
    for u in (0, math.pi):
        tube(b, [(6.6 + 0.62 * math.cos(26 * q + u), 0.62 * math.sin(26 * q + u), 0.6 + 9.5 * q) for q in t], 0.16, IRON * 5, 4, False, metal=1.0, rough=0.3)
    log(b, (2.8, 0, 4.0), (6.2, 0, 12.0), 0.35, IRON * 4, 6, metal=1.0, rough=0.3)
    for i in range(8):
        a = i * TAU / 8
        rock(b, 7.0 + 2.2 * math.cos(a), 1.7 * math.sin(a), 0.85, 1.5, n=6)
    man(b, 11.2, -3.4, 0.5, 0.9 + math.pi, (0.75, 0.24, 0.03), hat="helm", arms=(1.7, 0.4))
    b.ball((1.7, 0.6, 10.5), 0.5, (4.0, 1.7, 0.2), 6, pattern=255)


def small_vent(b):
    """A little cone that spits lava"""
    patch(b, 15, 11, 0.4, lambda x, y, t: code(0.35, 26 * t ** 2 - 7 * np.exp(-(((x - 0.35 * (y + 4)) / 2.6) ** 2)) * (y < 0) * 2.6 + 1), rings=7, n=36, pattern=30, id=0)
    n = 22
    t, a = np.meshgrid(np.linspace(0, 1, 10), np.linspace(0, TAU, n + 1), indexing="ij")
    q = np.interp(t, (0, 0.35, 0.70, 0.86, 0.93, 1), (9.4, 6.0, 3.6, 2.9, 2.3, 0.0)) * (0.86 + 0.28 * P.cloud(np.cos(a) * 2 + 3, np.sin(a) * 2 + t, 6, 3))
    z = np.interp(t, (0, 0.35, 0.70, 0.86, 0.93, 1), (-0.2, 5.0, 10.6, 12.6, 11.8, 10.9)) - 1.6 * np.exp(-(P.off(a, -math.pi / 2) / 0.35) ** 2) * (t > 0.6)
    lane = np.minimum.reduce([np.abs(P.off(a, w + 0.20 * np.sin(5 * t + s))) * np.maximum(q, 1.0) * (1.0 if t.shape else 1) - wide for w, wide, s in ((-math.pi / 2, 1.1, 0.0), (-0.45, 0.7, 1.0), (-2.75, 0.75, 2.0), (1.4, 0.7, 3.0))])
    away = np.where(t > 0.88, -10.0, np.where(lane < 0, lane * 9, lane * 24))
    X = np.stack([q * np.cos(a), q * np.sin(a) + 1.0, z], 2)
    sheet(b, X, code(0.35, away), pattern=30, id=0, rough=0.85, shade=0.95)
    r = b.rng
    for i in range(16):                                                         # drops in the air
        w, v, s = r.uniform(0, TAU), r.uniform(0.8, 5.0), r.uniform(0.3, 1.25)
        b.ball((v * s * math.cos(w), 1 + v * s * math.sin(w), 12 + 15.5 * s - 8.4 * s * s), 0.62 - 0.32 * s, np.array((5.0, 1.9, 0.24)) * (1.1 - 0.45 * s), 5, squash=1.4, pattern=255)
    fire(b, (0, 1.0, 11.0), 1.7, 6)
    for x, y, s in ((-11.5, 4, 1.7), (11.0, 5.0, 2.0), (12.2, -4, 1.3), (-9.6, -6.5, 1.4)):
        rock(b, x, y, s, 0.9)


def weather_station(b):
    """Where they listen to the mountain: dish, panel, tent roof, instruments"""
    sandy(b, 16, 9.5, 0.4, 0.8)
    for i in range(8):
        b.box((-10.5 + 2.35 * i, 1.6, 0.5), (2.25, 10, 0.7), WOOD * b.rng.uniform(1.1, 1.9), pattern=3, rough=0.85)
    for x in (-10.8, 5.0):
        for y in (-2.6, 6.0):
            log(b, (x, y, 0), (x, y, 9.6 if y < 0 else 11.4), 0.28, IRON * 4, 6, metal=0.7, rough=0.4)
    for j in range(8):                                                          # a cloth roof in stripes that sags a little
        X = np.array([[(-11.6 + 2.18 * (j + u), -3.6 + 10.6 * v, 9.4 + 2.2 * v - 0.9 * math.sin(math.pi * v) * (0.5 + 0.5 * math.sin(math.pi * (j + u) / 8))) for v in np.linspace(0, 1, 5)] for u in (0, 1)])
        sheet(b, X, CREAM * 0.95 if j % 2 else RUST * 1.5, (0, 0, 1), rough=0.9)
        b.quad([X[0, 0], X[1, 0], X[1, 0] - (0, 0.1, 1.2), X[0, 0] - (0, 0.1, 1.2)], CREAM * 0.95 if j % 2 else RUST * 1.5, rough=0.9)
    b.box((-5.5, 2.4, 1.2), (8.0, 2.6, 2.4), WOOD * 1.5, pattern=3)
    for x, c in ((-8.0, 0.8), (-5.4, 1.2), (-2.9, 0.9)):
        b.box((x, 2.4, 3.6), (1.9, 1.3, 1.6), IRON * 3 * c, rough=0.5)
        b.box((x, 1.72, 3.85), (1.4, 0.06, 1.0), (0.35, 0.9, 0.75), pattern=255)
    man(b, -6.2, -1.2, 1.2, math.pi, CREAM * 0.9, hat=None, arms=(0.9, 1.1))
    log(b, (10.5, 1.5, 0), (10.5, 1.5, 9.0), 0.5, IRON * 5, 7, metal=0.6, rough=0.4)
    with b.put(10.5, 1.5, 10.2, 0.35, 0.95):                                       # the dish looks up and to the front
        t, a = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, TAU, 19), indexing="ij")
        sheet(b, np.stack([4.6 * t * np.cos(a), 4.6 * t * np.sin(a), 1.7 * t * t], 2), (0.72, 0.72, 0.68), (0, 0, 1), rough=0.45, shade=1.0)
        for w in (0.5, 2.6, 4.7):
            b.bar((4.4 * math.cos(w), 4.4 * math.sin(w), 1.6), (0, 0, 4.6), 0.1, IRON * 4, 4, metal=1.0)
        b.ball((0, 0, 4.5), 0.5, RUST * 1.5, 7)
    log(b, (13.8, 4.0, 0), (13.8, 4.0, 19.0), 0.22, IRON * 5, 5, 0.12, metal=0.6)
    for k in range(3):
        a = k * TAU / 3
        b.bar((13.8, 4.0, 18.6), (13.8 + 1.4 * math.cos(a), 4 + 1.4 * math.sin(a), 18.6), 0.09, IRON * 4, 4)
        b.ball((13.8 + 1.5 * math.cos(a), 4 + 1.5 * math.sin(a), 18.6), 0.4, RUST * 1.6, 6)
    with b.put(8.0, -4.4, 0.4, 0.2):
        for x in (-2, 2):
            log(b, (x, 1.4, 0), (x, 0.6, 3.0), 0.16, IRON * 4, 4)
        X = np.array([[(-3.2 + 6.4 * u, -1.1 + 2.6 * v, 1.0 + 2.9 * v) for u in np.linspace(0, 1, 2)] for v in (0, 1)])
        b.quad([X[0, 0], X[0, 1], X[1, 1], X[1, 0]], (0.62, 0.62, 0.60), rough=0.4)
        for i in range(4):
            for j in range(2):
                f = lambda u, v: (-3.2 + 6.4 * u, -1.1 + 2.6 * v - 0.06, 1.0 + 2.9 * v + 0.05)
                b.quad([f((i + 0.06) / 4, (j + 0.06) / 2), f((i + 0.94) / 4, (j + 0.06) / 2), f((i + 0.94) / 4, (j + 0.94) / 2), f((i + 0.06) / 4, (j + 0.94) / 2)], (0.012, 0.045, 0.12), rough=0.12, coat=1.0)


def standing_stones(b):
    """Old stones with carved spirals around a fire place"""
    ground(b, 18, 11, 0.6, 0.5)
    for i, (x, y, h, w, turn) in enumerate(((-13, 1.5, 11, 3.4, 0.35), (-7.2, 5.5, 16, 4.2, 0.15), (0.2, 7.2, 20.5, 4.8, 0.0), (7.6, 5.4, 14.5, 4.2, -0.2), (13.4, 1.2, 9.5, 3.6, -0.4))):
        with b.put(x, y, 0.2, turn, b.rng.uniform(-0.05, 0.03), b.rng.uniform(-0.09, 0.09)):
            q = [(-w / 2, -0.5), (w / 2, -0.5), (w * 0.48, h * 0.5), (w * 0.40, h * 0.86), (w * 0.12, h), (-w * 0.28, h * 0.95), (-w * 0.46, h * 0.7)]
            cut(b, q, -1.1, 1.1, STONE * (0.85 + 0.13 * (i % 3)), pattern=22, rough=0.9)
            t = np.linspace(0, 1, 22)
            tube(b, [((0.12 + 0.27 * w * k) * math.cos(12 * k + i), -1.16, h * 0.68 + (0.12 + 0.27 * w * k) * math.sin(12 * k + i)) for k in t], 0.17, BLACK * 4, 4, False)
            for z in (0.26, 0.34):
                b.box((0, -1.12, h * z), (w * 0.7, 0.16, 0.38), BLACK * 4)
    b.box((3.0, -3.4, 0.4), (6.4, 3.0, 1.6), STONE * 1.2, 0.2, pattern=22)
    fire(b, (3.0, -3.4, 2.0), 1.1, 5)
    man(b, -3.8, -3.6, 0.55, 2.6, RUST * 1.6, arms=(0.3, 1.2))
    for x, y, h in ((-10, -3, 3.4), (10.6, -3.4, 4.0), (-1.8, 4.6, 3.2), (15, -2.0, 2.6)):
        tuft(b, x, y, h, 11)


def supply_wagon(b):
    sandy(b, 15.5, 8, 0.35, 0.85)
    for x in (-5.6, 5.0):
        for y in (-3.9, 3.9):                                                    # wheels with spokes
            R = 2.9
            a = np.linspace(0, TAU, 13)
            tube(b, [(x + R * math.cos(q), y, 0.2 + R + R * math.sin(q)) for q in a], 0.34, WOOD * 0.9, 5, False, pattern=3)
            for i in range(4):
                c, s = math.cos(i * math.pi / 4 + 0.2) * R, math.sin(i * math.pi / 4 + 0.2) * R
                b.bar((x - c, y, 0.2 + R - s), (x + c, y, 0.2 + R + s), 0.2, WOOD * 1.4, 4, pattern=3)
        b.bar((x, -4.3, 3.1), (x, 4.3, 3.1), 0.45, IRON * 3, 7, metal=0.8)
    b.box((-0.3, 0, 3.6), (16.5, 6.4, 0.7), WOOD * 1.2, pattern=3, bottom=True)
    for y in (-3.2, 3.2):
        for j in range(2):
            b.box((-0.3, y, 4.4 + 1.3 * j), (16.5, 0.35, 1.05), WOOD * (1.7, 1.3)[j], pattern=3, bottom=True)
        for x in (-8.2, -2.9, 2.4, 7.6):
            b.box((x, y * 1.06, 3.6), (0.6, 0.4, 3.6), WOOD * 0.9, pattern=3)
    for j in range(5):                                                           # hoops and a cloth over the back half
        x = -8.0 + 2.6 * j
        a = np.linspace(0, math.pi, 9)
        if j < 4:
            X = np.array([[(x + 2.6 * u, 3.3 * math.cos(q), 6.8 + 5.9 * math.sin(q) ** 0.8 - 0.30 * math.sin(math.pi * u)) for q in a] for u in (0, 0.5, 1)])
            sheet(b, X, CREAM * (0.95 if j % 2 else 0.82), rough=0.9)
        tube(b, [(x, 3.42 * math.cos(q), 6.8 + 6.0 * math.sin(q) ** 0.8) for q in a], 0.18, WOOD * 1.5, 4, False)
    fan(b, [(2.2, 3.2 * math.cos(q), 6.8 + 5.7 * math.sin(q) ** 0.8) for q in np.linspace(0, math.pi, 9)], (0.09, 0.05, 0.03), (1, 0, 0))
    crate(b, 6.4, 1.6, 4.3, 2.6, 0.2, 1.3)
    log(b, (8.0, 0, 3.6), (14.0, 0, 1.0), 0.35, WOOD * 1.3, 6)
    barrel(b, 10.5, -4.6, 0.3, 1.5, 4.0, TEAL * 1.3)
    man(b, 11.0, 3.2, 0.4, 0.5, TEAL * 1.7, arms=(0.6, 1.0))
    lantern(b, -9.0, -2.6, 5.0, 0.8)


def water_tank(b):
    """A tank on legs with a pump and barrels under it"""
    ground(b, 12, 8.5, 0.5, 0.2)
    for x in (-3.8, 3.8):
        for y in (-3.4, 3.4):
            log(b, (x * 1.25, y * 1.2, 0), (x, y, 12.2), 0.5, WOOD * 1.1, 6)
    for z0, z1 in ((1.5, 6.5), (6.5, 11.5)):
        for x, y, u, v in ((-1, -1, 1, -1), (1, -1, 1, 1), (1, 1, -1, 1), (-1, 1, -1, -1)):
            k, l = (3.8 * (1.25 - 0.25 * z / 12.2) for z in (z0, z1))
            b.bar((x * k, y * k * 0.9, z0), (u * l, v * l * 0.9, z1), 0.24, WOOD * 1.7, 4, pattern=3)
    b.box((0, 0, 12.0), (11.0, 10.0, 0.7), WOOD * 1.4, pattern=3, bottom=True)
    for i in range(16):
        a, c = i * TAU / 16, (i + 1) * TAU / 16
        b.quad([(4.7 * math.cos(a), 4.5 * math.sin(a), 12.7), (4.7 * math.cos(c), 4.5 * math.sin(c), 12.7), (4.5 * math.cos(c), 4.3 * math.sin(c), 19.4), (4.5 * math.cos(a), 4.3 * math.sin(a), 19.4)], TEAL * (1.5 if i % 2 else 1.2), pattern=3, rough=0.7)
    for z in (13.6, 16.0, 18.4):
        b.lathe((0, 0, z), [(4.78, 0), (4.76, 0.4)], IRON * 2.5, 16, squash=0.96, metal=0.9, rough=0.45)
    b.lathe((0, 0, 19.3), [(5.4, 0), (2.8, 2.0), (0, 3.6)], RUST * 1.1, 12, smooth=False, pattern=3, rough=0.8)
    tube(b, [(0, -3.6, 13.5), (0, -5.4, 13.2), (0, -5.7, 12.0), (0, -5.7, 6.0)], 0.42, IRON * 4, 7, metal=0.9, rough=0.4)
    b.bar((0, -5.7, 5.9), (0, -5.7, 3.2), 0.24, (0.35, 0.60, 0.62), 6, rough=0.1, coat=1.0)
    b.lathe((0, -5.7, 0.4), [(1.7, 0), (1.9, 2.6), (1.7, 2.6), (1.6, 2.1), (0, 2.1)], WOOD * 1.3, 11, smooth=False, pattern=3)
    fan(b, [(1.6 * math.cos(q), -5.7 + 1.6 * math.sin(q), 2.75) for q in np.linspace(0, TAU, 11)[:-1]], (0.03, 0.30, 0.33), (0, 0, 1), rough=0.05, coat=1.0)
    barrel(b, -8.2, -1.0, 0.4, 1.6, 4.4)
    barrel(b, -8.0, 2.6, 0.4, 1.6, 4.4, MUSTARD * 0.8)
    barrel(b, -8.6, -4.4, 0.4, 1.5, 4.2, None, 1.2)
    man(b, 4.6, -5.4, 0.5, 1.2, CREAM * 0.75, arms=(1.0, 0.6))


def green_islet(b):
    """Where rain stays: two palms, a small pond and a hanging bed"""
    patch(b, 16, 10.5, lambda x, y, t: 1.1 * (1 - t ** 3) + 0.4 * P.noise(x / 4, y / 4, 2) * (1 - t), lambda x, y, t: np.where(t[..., None] > 0.86, SAND * 0.9, GREEN * 1.2) * (0.75 + 0.5 * P.cloud(x / 5, y / 5, 3, 3))[..., None], pattern=22, rings=6)
    patch(b, 6.0, 3.2, 0.42, (0.03, 0.30, 0.31), (2.0, -4.6), 2, 20, pattern=0, rough=0.05, coat=1.0)
    with b.put(2.0, -4.6, 1.0):
        patch(b, 5.6, 2.9, 0.42, (0.03, 0.34, 0.35), rings=2, n=20, pattern=0, rough=0.05, coat=1.0)
    for i in range(12):
        a = i * TAU / 12
        rock(b, 2 + 6.1 * math.cos(a), -4.6 + 3.3 * math.sin(a), b.rng.uniform(0.6, 1.1), 1.7, 1.2, n=6)
    b.tree((-9.5, 2.0, 0.5), 19.5, (0.10, 0.25, 0.04), "palm")
    b.tree((9.8, 3.4, 0.5), 16.0, (0.12, 0.27, 0.04), "palm")
    b.tree((0.5, 7.0, 0.4), 11.0, (0.08, 0.22, 0.05), "palm")
    X = np.array([[(-9.3 + 19.0 * u, 2.2 + 1.2 * u + (v - 0.5) * 2.6 * math.sin(math.pi * u) ** 0.6, 7.4 - 3.9 * math.sin(math.pi * u) + 1.3 * abs(v - 0.5) * math.sin(math.pi * u)) for v in (0, 0.5, 1)] for u in np.linspace(0, 1, 11)])
    c = np.array([(RUST * 1.7 if i % 2 else CREAM) for i in range(11)])
    sheet(b, X, np.repeat(c[:, None], 3, 1), (0, 0, 1), rough=0.9)
    for x, y, h in ((-4, -1, 3.0), (-12, -2, 3.6), (6.5, 0, 2.6), (12.6, 0, 3.4), (-6.4, 5, 3.0)):
        tuft(b, x, y, h, 9, GREEN * 1.8, 0.8)


def dig_site(b):
    """People who dig for old things: a square with strings, half a statue, a sun roof"""
    sandy(b, 19, 10.5, 0.8, 1.1)
    dark = SAND * 0.42
    b.quad([(-10.5, -6.5, 0.95), (6.0, -6.5, 0.95), (6.0, 4.0, 0.95), (-10.5, 4.0, 0.95)], dark, pattern=22, rough=0.95)
    for x0, y0, x1, y1 in ((-11, -7, 6.5, -7), (-11, 4.5, 6.5, 4.5), (-11, -7, -11, 4.5), (6.5, -7, 6.5, 4.5)):
        log(b, (x0, y0, 0.85), (x1, y1, 0.85), 0.5, SAND * 1.3, 5, pattern=3)
    for x in (-11, -5.2, 0.6, 6.5):
        for y in (-7, 4.5):
            log(b, (x, y, 0.5), (x, y, 3.0), 0.17, WOOD * 1.7, 4)
        b.bar((x, -7, 2.7), (x, 4.5, 2.7), 0.07, CREAM, 4)
    for y in (-7, 4.5):
        b.bar((-11, y, 2.7), (6.5, y, 2.7), 0.07, CREAM, 4)
    with b.put(-5.0, 0.6, 0.6, 0.4, -0.08, 0.16):                                  # the head of a statue looks out of the ground
        b.box((0, 0, 0), (4.6, 4.2, 5.4), STONE * 1.35, taper=0.9, pattern=4)
        b.box((0, -2.0, 3.6), (4.6, 0.9, 0.9), STONE * 1.2, pattern=4)
        b.box((0, -2.3, 1.7), (1.0, 1.0, 2.1), STONE * 1.25, taper=0.7, pattern=4)
        for s in (-1, 1):
            b.box((1.25 * s, -2.12, 2.75), (1.1, 0.2, 0.7), BLACK * 2)
            b.box((2.5 * s, 0, 1.4), (0.6, 1.4, 2.8), STONE * 1.05, pattern=4)
        b.box((0, -2.15, 0.75), (2.2, 0.4, 0.5), STONE * 0.6)
        for j in range(3):
            b.box((0, 0, 5.4 + 0.95 * j), (5.4 - 1.1 * j, 4.8 - 1.0 * j, 0.95), STONE * (1.0 + 0.2 * (j % 2)), pattern=4, bottom=True)
    b.lathe((2.6, -2.8, 0.9), [(0.6, 0), (1.45, 1.0), (1.35, 2.0), (0.6, 2.7), (0.85, 3.2), (0.6, 3.1), (0, 2.7)], RUST * 1.9, 11, rough=0.6)
    b.lathe((2.6, -2.8, 2.2), [(1.47, 0), (1.46, 0.4)], CREAM, 11)
    man(b, 0.2, -0.8, 0.9, 1.3, CREAM * 0.8, arms=(1.1, 0.9))
    man(b, 9.8, -3.6, 0.8, -0.9, TEAL * 1.7, arms=(0.9, 0.9))
    for x in (7.8, 16.6):
        for y in (0.2, 7.2):
            log(b, (x, y, 0), (x, y, 10.5 + (y > 1) * 1.6), 0.24, WOOD * 1.5, 5)
    for j in range(6):
        X = np.array([[(6.9 + 1.77 * (j + u), -0.8 + 8.8 * v, 10.4 + 1.9 * v - 1.0 * math.sin(math.pi * v)) for v in np.linspace(0, 1, 4)] for u in (0, 1)])
        sheet(b, X, TEAL * 1.35 if j % 2 else CREAM * 0.95, (0, 0, 1), rough=0.9)
    b.box((12.2, 3.6, 3.0), (7.0, 3.6, 0.4), WOOD * 1.8, pattern=3, bottom=True)
    for x in (9.2, 15.2):
        b.box((x, 3.6, 0.6), (0.5, 3.0, 2.4), WOOD * 1.3, pattern=3)
    b.lathe((10.8, 3.6, 3.4), [(0.5, 0), (0.9, 0.7), (0.4, 1.7), (0.6, 2.0), (0, 1.8)], MUSTARD * 0.8, 9, rough=0.5)
    b.box((13.2, 3.4, 3.4), (2.6, 1.9, 0.1), CREAM, 0.2)
    crate(b, 15.0, -4.4, 0.6, 3.0, 0.3)
    for _ in range(5):
        rock(b, -14.5 + b.rng.uniform(-1.6, 1.6), b.rng.uniform(-2, 3), 1.3, 1.9, 0.9, n=6, color=SAND * 0.5)


# ---- row 2: whole places, 20 to 62 cm high, some of them low
def hut(b, x, y, z, w, d, h, turn=0.0, wall=None, roof="straw", tone=1.0, door=0.0, windows=(), rise=0.62, legs=0.0):
    """A house of boards; its gable looks to the side, its door to the front. door = where it is (share of the width)"""
    wall = WOOD * 1.7 if wall is None else np.asarray(wall)
    with b.put(x, y, z, turn):
        if legs:
            for u in (-0.42, 0.0, 0.42):
                for v in (-0.38, 0.38):
                    log(b, (u * w, v * d, -legs), (u * w, v * d, 0.4), 0.5, WOOD * 0.8, 6)
        b.box((0, 0, 0), (w + 1.4, d + 1.4, 0.9), WOOD * 1.1, pattern=3, bottom=True)
        b.box((0, 0, 0.9), (w, d, h - 0.9), wall, pattern=33, id=3, rough=0.85)
        for u in (-1, 1):
            for v in (-1, 1):
                b.box((u * w / 2, v * d / 2, 0.9), (0.75, 0.75, h - 0.7), WOOD * 0.8, pattern=3)
        top = h + d * rise
        for u in (-1, 1):                                                        # the gables
            b.add([(u * w / 2, -d / 2, h), (u * w / 2, d / 2, h), (u * w / 2, 0, top)], np.tile((u, 0, 0.0), (3, 1)), [(0, 1, 2)], wall * 0.85, pattern=33, id=3)
        e, over = 1.35, 1.8
        k = dict(pattern=33, id=1, rough=0.95) if roof == "straw" else dict(pattern=3, rough=0.7)
        n = 5 if roof == "straw" else max(int(w / 2.2), 4)
        for v in (-1, 1):
            for i in range(n):
                p, q = -w / 2 - over + (w + 2 * over) * i / n, -w / 2 - over + (w + 2 * over) * (i + 1) / n
                c = np.asarray((0.42, 0.27, 0.10) if roof == "straw" else roof) * tone * (b.rng.uniform(0.9, 1.1) if roof == "straw" else (1.0 if i % 2 else 0.78))
                lo, hi = (v * (d / 2 * e), h - d / 2 * (e - 1) * rise * 2 + 0.3), (0, top + 0.6)
                b.quad([(p, lo[0], lo[1]), (q, lo[0], lo[1]), (q, *hi), (p, *hi)][::1 if v < 0 else -1], c, shade=1.0, **k)
                b.quad([(p, lo[0], lo[1] - 0.8), (q, lo[0], lo[1] - 0.8), (q, lo[0], lo[1]), (p, lo[0], lo[1])], c * 0.6, **dict(k, pattern=3))
                b.quad([(p, lo[0], lo[1] - 0.8), (q, lo[0], lo[1] - 0.8), (q, 0, top - 0.2), (p, 0, top - 0.2)], c * 0.35, shade=0.6, **dict(k, pattern=3))
        for u in (-1, 1):
            for v in (-1, 1):
                b.bar((u * (w / 2 + over), v * d / 2 * e, h - d / 2 * (e - 1) * rise * 2), (u * (w / 2 + over), -v * 0.6, top + 1.3), 0.38, WOOD * 1.1, 5, pattern=3)
        log(b, (-w / 2 - over - 0.5, 0, top + 0.6), (w / 2 + over + 0.5, 0, top + 0.6), 0.5, WOOD * 1.2, 6)
        f = -d / 2 - 0.05
        if door is not None:
            p = door * w
            b.box((p, f, 0.9), (3.6, 0.35, 6.4), WOOD * 0.55, pattern=3)
            b.box((p, f - 0.15, 0.9), (2.8, 0.3, 5.8), TEAL * 1.1 if tone >= 1 else RUST * 1.3, pattern=33, id=3)
            b.box((p, f - 1.0, 0), (3.6, 1.8, 0.55), WOOD * 1.3, pattern=3)
        for q in windows:
            b.box((q * w, f, h * 0.42), (3.3, 0.4, 3.1), WOOD * 0.6, pattern=3)
            b.box((q * w, f - 0.12, h * 0.42 + 0.4), (2.5, 0.35, 2.3), (2.6, 1.45, 0.45), pattern=255)
            b.box((q * w, f - 0.3, h * 0.42 + 0.4), (0.25, 0.3, 2.3), WOOD * 0.8)


def fire_temple(b):
    """A temple of steps, old and partly broken, with a fire that still burns"""
    ground(b, 47, 18, 0.6, 0.5)
    warm = STONE * (1.25, 1.08, 0.88)
    size = [(80, 31, 6.5), (64, 26, 6.5), (49, 19.5, 6.5)]
    z = 0.0
    for k, (w, d, h) in enumerate(size):
        b.box((0, 3, z), (w - 1.2, d - 1.2, h - 0.1), warm * 0.8, pattern=4)
        gone = (lambda q, s=0.6 + k: h * (0.45 if P.noise(q / 5, k * 3.3, 4) > 0.80 else 1)) if k != 1 else h
        for u in (-1, 1):                                                        # the front, left and right of the stairs
            blocks(b, min(u * 7.5, u * w / 2), max(u * 7.5, u * w / 2), 3 - d / 2, z, gone, 1.8, (6.3, 3.25), warm)
            with b.put(u * (w / 2 - 0.6), 3, 0, u * math.pi / 2):
                blocks(b, -d / 2, d / 2, 0, z, h, 1.4, (6.5, 3.25), warm)
        b.box((0, 3, z + h - 0.5), (w + 1.0, d + 1.0, 0.9), warm * 1.12, pattern=4, bottom=True)
        z += h
    n, y0, y1 = 13, -18.0, -6.2
    for i in range(n):
        y = y0 + (y1 - y0) * i / n
        b.box((0, (y + 3) / 2 - 1, i * z / n), (12.0, 5 - y, z / n), warm * b.rng.uniform(0.95, 1.2), pattern=4)
    for s in (-1, 1):
        cut_ = [(y0 - 1.0, 0), (y0 - 1.0, 2.6), (y1, z + 1.6), (y1 + 4, z + 1.6), (y1 + 4, 0)]
        with b.put(s * 7.2, 0, 0, math.pi / 2):
            cut(b, cut_, -1.2, 1.2, warm * 0.95, pattern=4)
        b.box((s * 7.2, y0 - 0.6, 0), (3.6, 3.4, 4.2), warm * 1.1, pattern=4)
        b.lathe((s * 7.2, y0 - 0.6, 4.2), [(0.8, 0), (1.8, 1.0), (1.9, 1.5), (0, 1.2)], IRON * 4, 10, metal=0.8, rough=0.4)
        fire(b, (s * 7.2, y0 - 0.6, 5.3), 1.7, 5)
    b.box((0, 6.5, z), (34, 9.5, 1.4), warm * 1.1, pattern=4)                      # the hall on top
    z += 1.4
    b.box((0, 9.0, z), (25, 4.0, 14.5), warm * 0.75, pattern=4)
    cut(b, [(-3.4, z), (3.4, z), (3.0, z + 8), (0, z + 10.2), (-3.0, z + 8)], 6.6, 7.2, BLACK * 2)
    fire(b, (0, 5.4, z + 0.2), 2.3, 6)
    for i, x in enumerate((-14.5, -9.0, 9.0, 14.5)):
        h = (14.5, 14.5, 14.5, 7.6)[i]
        b.box((x, 3.9, z), (3.6, 3.6, 1.1), warm * 1.2, pattern=4)
        for j in range(int(h / 2.7)):
            b.cylinder((x + b.rng.uniform(-0.12, 0.12), 3.9, z + 1.1 + 2.62 * j), 1.45 - 0.03 * j, 2.6, warm * b.rng.uniform(0.85, 1.25), 9, pattern=4)
        if i < 3:
            b.box((x, 3.9, z + 14.1), (3.8, 3.8, 1.0), warm * 1.25, pattern=4, bottom=True)
    b.box((-4.4, 3.9, z + 15.1), (24.5, 4.4, 2.6), warm, pattern=4, bottom=True)
    b.box((-3.0, 8.0, z + 15.1), (29, 7.0, 2.4), warm * 0.9, pattern=4, bottom=True)
    b.box((-4.0, 6.5, z + 17.6), (24, 6.5, 2.8), warm * 1.12, taper=0.9, pattern=4)
    for i, h in enumerate((4.5, 6.5, 9.0, 6.5, 3.0)):                                 # the comb on the roof, a sun in its middle
        b.box((-12.4 + 4.2 * i, 6.9, z + 20.4), (3.9, 2.6, h), warm * (1.2 if i == 2 else 0.95), taper=0.86, pattern=4)
    q = np.linspace(0, TAU, 17)[:-1]
    cut(b, [(-4.0 + 2.7 * math.cos(a), z + 24.8 + 2.7 * math.sin(a)) for a in q], 5.0, 6.2, MUSTARD * 0.9, metal=0.5, rough=0.4)
    for a in np.arange(8) * TAU / 8 + 0.2:
        with b.put(-4.0, 5.4, z + 24.8, 0, 0, a):
            cut(b, [(-0.6, 3.0), (0.6, 3.0), (0, 4.9)], -0.3, 0.3, MUSTARD * 0.9, metal=0.5, rough=0.4)
    for x, y, zz, t in ((21, -12.5, 0.4, 0.5), (27, -9.5, 0.3, 1.2), (-24, -14, 0.4, 0.2), (17, -2.0, 13.0, 0.4), (-33, -12.4, 0.3, 0.9)):
        b.box((x, y, zz), (4.6, 3.2, 2.4), warm * b.rng.uniform(0.8, 1.2), t, pattern=4)
    with b.put(32, -11.5, 1.7, 0.4, math.pi / 2):
        b.cylinder((0, 0, -4), 1.5, 8.0, warm * 1.1, 9, pattern=4)
    for x, y, zz, h in ((-20, -8.5, 6.6, 4), (28, -3, 6.6, 3.5), (-29, -11.6, 0.5, 5), (13, -13.5, 0.5, 4), (-13, 0, 13, 3.4), (38, -7, 0.5, 4.5)):
        tuft(b, x, y, h, 10, GREEN * 1.7, zz)
    man(b, 1.8, -17.2, 1.4, math.pi - 0.3, TEAL * 1.7, arms=(0.3, 1.3))


def fortress(b):
    """A gate with two towers, one of them broken; the way goes through"""
    ground(b, 48, 17, 0.6, 0.25)
    cool = STONE * (0.82, 0.90, 1.05)
    R = 7.2
    hole = lambda x, z: abs(x) < R + 1.2 and z < 10.5 + math.sqrt(max((R + 1.6) ** 2 - x * x, 0))
    blocks(b, -31, 31, 2, 0, lambda x: 27.0, 7.0, (6.2, 3.0), cool, hole)
    b.box((0, 2, 26.4), (62, 9.0, 1.4), cool * 1.2, pattern=4, bottom=True)
    for i in range(11):
        if i not in (8,):
            b.box((-28.5 + 5.7 * i, -1.6, 27.8), (3.5, 1.7, 3.6), cool * b.rng.uniform(0.9, 1.25), pattern=4)
    arch(b, 0, 2, 10.5, R, 2.6, 9.2, 11, cool * 1.25)
    for s in (-1, 1):
        for j in range(3):
            b.box((s * (R + 1.3), 2, 3.5 * j), (2.8, 9.2, 3.45), cool * b.rng.uniform(1.0, 1.35), pattern=4)
        with b.put(s * R, -2.0, 0, s * 1.15):                                       # the wings of the gate stand open
            q = [(0, 0.4), (-s * 6.6, 0.4), (-s * 6.6, 16.0), (-s * 3.0, 14.2), (0, 10.2)]
            cut(b, q, -0.5, 0.5, WOOD * 1.25, pattern=33, id=3)
            for z in (3.0, 9.5):
                b.box((-s * 3.3, -0.62, z), (6.4, 0.25, 0.9), IRON * 2, metal=0.9, rough=0.4)
    for x in (-4.6, -2.3, 0, 2.3, 4.6):                                           # the iron teeth above
        b.box((x, 1.2, 13.2 - abs(x) * 0.4), (0.7, 0.6, 5.0), IRON * 1.8, metal=0.9, rough=0.45)
        b.cone((x, 1.2, 13.3 - abs(x) * 0.4), 0.6, -1.4, IRON * 1.8, 4)
    tower(b, -38, 1.5, 9.4, 40, cool, 16, 3.3, 0.86)
    b.lathe((-38, 1.5, 39.6), [(8.2, 0), (9.8, 1.6), (9.8, 3.0), (0, 3.0)], cool * 1.2, 16, smooth=False, pattern=4)
    for i in range(9):
        a = i * TAU / 9 - 0.2
        b.box((-38 + 8.9 * math.cos(a), 1.5 + 8.9 * math.sin(a), 42.4), (1.6, 3.2, 2.8), cool * 1.2, a, pattern=4)
    b.lathe((-38, 1.5, 44.8), [(8.0, 0), (5.2, 4.6), (2.2, 9.6), (0, 14.0)], TEAL * 1.15, 14, smooth=False, pattern=3, rough=0.7)
    log(b, (-38, 1.5, 58), (-38, 1.5, 61.6), 0.22, WOOD, 5)
    cloth(b, (-38, 1.5, 61.4), (1, -0.15, 0), 9, 3.0, (RUST * 1.9, CREAM), 0.6, 6)
    tower(b, 38, 1.5, 9.4, 35, cool * 0.95, 16, 3.3, 0.88, 13)
    for x, z in ((-38, 27), (-38, 14), (38, 13)):
        cut(b, [(x - 0.9, z), (x + 0.9, z), (x + 0.9, z + 3.4), (x, z + 4.4), (x - 0.9, z + 3.4)], -8.3, -7.0, (2.4, 1.2, 0.3) if x < 0 else BLACK * 2, pattern=255 if x < 0 else 0)
    for s in (-1, 1):
        banner(b, s * 18.5, -2.2, 24.2, 5.4, 15, (TEAL, TEAL, CREAM, TEAL, TEAL) if s < 0 else (RUST * 1.5, RUST * 1.5, CREAM, RUST * 1.5, RUST * 1.5))
        log(b, (s * 11.4, -1.9, 9.0), (s * 11.4, -3.6, 11.2), 0.35, WOOD * 0.9, 5, 0.5)
        fire(b, (s * 11.4, -3.6, 11.2), 1.25, 5)
    for i in range(6):
        for j in range(4):
            b.box((-5.1 + 3.4 * j + b.rng.uniform(-0.2, 0.2), -13.2 + 3.5 * i, 0.1), (3.2, 3.3, 0.8 + b.rng.uniform(-0.1, 0.15)), cool * b.rng.uniform(0.9, 1.4), b.rng.uniform(-0.05, 0.05), pattern=4)
    for i in range(3):                                                           # what fell from the broken tower
        b.box((30 + b.rng.uniform(-3, 13), -10.5 + b.rng.uniform(-3, 2.0), 0.2), (3.6, 2.6, 2.3), cool * b.rng.uniform(0.8, 1.2), b.rng.uniform(0, 3), pattern=4)
    man(b, 8.6, -7.6, 0.5, 0.2, RUST * 1.5, hat="helm", arms=(0.1, 0.8))
    log(b, (9.9, -9.2, 0.5), (9.9, -9.2, 10.0), 0.16, WOOD * 1.8, 4)
    b.cone((9.9, -9.2, 9.8), 0.5, 1.9, IRON * 6, 4, metal=1.0, rough=0.3)
    man(b, -17, -0.4, 27.8, 0, TEAL * 1.6, hat="helm")
    for x in (-27, -22, 22):
        tuft(b, x, -5.0, 4.0, 10)


def watch_tower(b):
    """Two towers of wood with a bridge between them, and a fence of stakes"""
    ground(b, 34, 16, 0.6, 0.35)
    WD = WOOD * 1.35

    def one(x, y, h, w, roof):
        for u in (-1, 1):
            for v in (-1, 1):
                log(b, (x + u * w * 1.4, y + v * w * 1.2, 0), (x + u * w, y + v * w * 0.9, h + 9.5), 0.75, WD, 7, 0.55)
        for k in range(3):
            z0, z1 = 1.5 + (h - 1.5) * k / 3, 1.5 + (h - 1.5) * (k + 1) / 3
            e0, e1 = 1 + 0.4 * (1 - z0 / h), 1 + 0.4 * (1 - z1 / h)
            for (u, v), (p, q) in zip(((-1, -1), (1, -1), (1, 1), (-1, 1)), ((1, -1), (1, 1), (-1, 1), (-1, -1))):
                b.bar((x + u * w * e0, y + v * w * 0.9 * e0, z0), (x + p * w * e1, y + q * w * 0.9 * e1, z1), 0.35, WOOD * 1.8, 5, pattern=3)
                b.bar((x + u * w * e1, y + v * w * 0.9 * e1, z1), (x + p * w * e1, y + q * w * 0.9 * e1, z1), 0.42, WOOD * 1.1, 5, pattern=3)
        for i in range(6):
            b.box((x, y - w * 1.15 + w * 2.3 * (i + 0.5) / 6, h), (w * 2.7, w * 2.3 / 6 * 0.95, 0.7), WOOD * b.rng.uniform(1.2, 2.0), pattern=3, bottom=True)
        for (u, v), (p, q) in zip(((-1, -1), (1, -1), (1, 1), (-1, 1)), ((1, -1), (1, 1), (-1, 1), (-1, -1))):
            for z in (2.0, 3.8):
                b.bar((x + u * w, y + v * w * 0.9, h + z), (x + p * w, y + q * w * 0.9, h + z), 0.3, WOOD * 1.7, 5, pattern=3)
        with b.put(x, y, h + 8.6):                                                # a roof of straw with four sides
            for k in range(3):
                f, g = w * 1.75 * (1 - k / 3.3), w * 1.75 * (1 - (k + 1.25) / 3.3)
                b.lathe((0, 0, 3.0 * k), [(f * 1.35, 0), (max(g, 0.05) * 1.35, 4.0)], np.asarray(roof) * (0.85 + 0.15 * k), 4, smooth=False, turn=math.pi / 4, squash=0.94, pattern=33, id=1, rough=0.95)
        lantern(b, x + w * 0.55, y - w * 0.9, h + 4.2, 1.0)
    one(-12.5, 3, 39, 5.6, (0.44, 0.27, 0.09))
    one(15.0, 4, 23, 5.0, (0.40, 0.23, 0.08))
    for y in (0.6, 6.0):                                                         # the bridge goes down from the high one to the low one
        rope(b, (-6.8, y, 42.6), (10.2, y, 26.6), 1.6, 0.2, 8)
        rope(b, (-6.8, y, 39.4), (10.2, y, 23.4), 1.6, 0.2, 8)
        for i in range(1, 7):
            t = i / 7
            x, z = -6.8 + 17 * t, 39.4 - 16 * t - 6.4 * t * (1 - t)
            b.bar((x, y, z), (x, y, z + 3.2), 0.11, ROPE, 4)
    for i in range(16):
        t = (i + 0.5) / 16
        b.box((-6.8 + 17 * t, 3.3, 39.2 - 16 * t - 6.4 * t * (1 - t)), (1.0, 5.6, 0.45), WOOD * b.rng.uniform(1.0, 2.0), pattern=3, bottom=True)
    for i in range(17):                                                          # a ladder at the front
        b.bar((-15.0, -3.6 + 1.3 * i / 17, 1.6 + 2.3 * i), (-11.8, -3.6 + 1.3 * i / 17, 1.6 + 2.3 * i), 0.26, WOOD * 1.9, 4, pattern=3)
    for x in (-15.2, -11.6):
        log(b, (x, -3.9, 0), (x, -2.4, 42.5), 0.34, WOOD * 1.2, 5)
    man(b, -13.4, -4.4, 12.6, math.pi, RUST * 1.5, arms=(1.7, 1.3))
    man(b, 13.4, 0.6, 23.7, 0, TEAL * 1.7, arms=(0.4, 1.6))
    log(b, (-12.5, 3, 56), (-12.5, 3, 61.5), 0.22, WOOD, 5)
    cloth(b, (-12.5, 3, 61.2), (1, -0.2, 0), 10, 3.2, (RUST * 1.8, CREAM, RUST * 1.8), 0.7, 6)
    for i in range(22):
        x = -31 + 2.95 * i
        if not 5 < i < 9:
            y, h = -10.5 + 2.0 * (abs(x) / 31) ** 2 * 4, b.rng.uniform(6.6, 8.6)
            tube(b, [(x, y, -0.2), (x + b.rng.uniform(-0.3, 0.3), y - 0.3, h - 1.8), (x + b.rng.uniform(-0.3, 0.3), y - 0.3, h)], [0.95, 0.88, 0.05], WOOD * b.rng.uniform(0.9, 1.7), 6, False, pattern=3)
    for s in ((-31, -14.5), (-4.5, 32)):
        rope(b, (s[0], -10.6, 4.6), (s[1], -10.6, 4.6), 0, 0.24, 1)
    barrel(b, 6.0, -6.4, 0.5, 1.8, 4.8)
    crate(b, 24.5, -3.8, 0.5, 4.2, 0.2)
    crate(b, 24.0, -3.7, 4.7, 3.0, 0.7, 1.3)


def miners_village(b):
    """Three huts at different heights, stairs, a line with washing"""
    ground(b, 47, 19, 0.6, 0.45)
    crag(b, 26, 9, 20, 11, 10.5, 0.86, 20, 7, 0.4)
    crag(b, 8, 14, 11, 6, 6.5, 0.8, 14, 6, 0.3)
    hut(b, -28, 5, 0.4, 20, 13, 11.5, 0.12, WOOD * 2.0, "straw", 1.0, -0.18, (0.24,))
    hut(b, 25, 7.5, 13.0, 19, 12.5, 11.0, -0.10, STONE * 1.7, tuple(RUST * 1.25), 1.0, 0.22, (-0.22,), 0.72, 4.0)
    hut(b, -2.0, 9, 7.4, 14, 10.5, 10.5, 0.0, TEAL * 1.5, "straw", 0.9, 0.18, (-0.24,), 0.85, 7.0)
    for i in range(7):                                                            # stairs up to the high house
        b.box((12.5 + 1.55 * i, -5.5 + 0.75 * i, 1.2 + 1.75 * i), (2.0, 4.2, 0.5), WOOD * 1.8, 0.45, pattern=3, bottom=True)
    for s in (0, 1):
        log(b, (11.3 + 1.7 * s, -7.4 + 4.1 * s, 0.2), (23.0 + 1.7 * s, -1.8 + 4.1 * s, 13.6), 0.35, WOOD, 5)
    with b.put(-36.2, 6, 0):                                                      # chimneys
        b.box((0, 0, 0), (3.6, 3.6, 21), STONE * 0.95, taper=0.8, pattern=4)
        b.box((0, 0, 21), (3.6, 3.6, 1.0), STONE * 1.3, pattern=4, bottom=True)
        b.ball((0, 0, 22.0), 1.0, (3.4, 1.1, 0.14), 6, squash=0.4, pattern=255)
    tube(b, [(31, 9, 20), (31, 9, 33), (31, 8.0, 34)], 0.8, IRON * 4, 8, metal=0.8, rough=0.5)
    for y, z in ((0.4, 18.6),):
        rope(b, (-16.8, y, z), (12.0, y - 2.4, z - 1.6), 1.6, 0.13, 8)
    log(b, (12.0, -2.0, 0), (12.0, -2.0, 17.4), 0.4, WOOD * 1.2, 6)
    for i, c in enumerate((CREAM, RUST * 1.8, TEAL * 1.7, CREAM * 0.9, MUSTARD * 0.9)):
        x = -10.5 + 4.2 * i
        t = (x + 16.8) / 28.8
        z = 18.6 - 1.6 * t - 6.4 * t * (1 - t)
        cut(b, [(x - 1.5, z), (x + 1.5, z), (x + 1.3, z - 3.6 - 0.9 * (i % 2)), (x - 1.4, z - 3.8)], 0.3 - 2.4 * t, 0.42 - 2.4 * t, c, rough=0.9)
    lamp_post(b, -15.6, -9.0, 15, 1, 1.25)
    crate(b, -39, -7.4, 0.5, 4.4, 0.3)
    barrel(b, -34.4, -7.8, 0.5, 1.8, 4.8)
    barrel(b, 31.8, -7.6, 0.4, 1.9, 5.0, MUSTARD * 0.8)
    man(b, -23.5, -7.4, 0.5, 0.9, MUSTARD, hat="helm", arms=(0.6, 1.2), big=1.1)
    man(b, -19.5, -7.8, 0.5, -1.0, CREAM * 0.8, arms=(1.0, 0.3), big=1.1)
    man(b, 14.8, -4.6, 3.0, 1.9, TEAL * 1.6, arms=(0.8, 0.3), big=1.1)
    log(b, (0, -10.5, 1.2), (7.5, -11.5, 1.2), 1.0, WOOD * 0.9, 8)
    for x, y, h in ((-43, -4, 4), (38, -6, 5), (20, -10, 3.4), (-9, -12, 3.2), (42, 0, 4)):
        tuft(b, x, y, h, 11, GREEN * 1.6 if h > 4 else DRY)


def mine_mouth(b):
    """The way into the mountain: timber, rails, a cart, lamps"""
    ground(b, 46, 19, 0.6, 0.35)
    crag(b, -23, 8, 19, 10.5, 34, 0.55, 18, 10, 0.55)
    crag(b, 24, 9, 20, 9.5, 27, 0.6, 18, 9, 0.35)
    crag(b, 0, 11, 17, 8.0, 45, 0.45, 18, 11, 0.65)
    crag(b, -38, 1, 7, 6, 14, 0.6, 12, 7, 0.1)
    crag(b, 39, 2, 6, 6, 11, 0.6, 12, 7, 0.4)
    b.box((0, 3.6, 0), (15.5, 11, 16.5), (0.055, 0.04, 0.035), pattern=22)            # the tunnel: a dark box that a lamp shines into
    b.quad([(-6.4, -2.0, 0.5), (6.4, -2.0, 0.5), (5.6, -2.0, 14.4), (-5.6, -2.0, 14.4)], (0.008, 0.006, 0.005))
    shine(b, 0, -2.1, 5.5, 5.6, 8.4, (1.7, 0.62, 0.12), floor=0.6)
    for y, k in ((-7.2, 1.0), (-2.4, 0.95)):
        for s in (-1, 1):
            log(b, (s * 7.6, y, 0), (s * 6.3, y, 15.2 * k), 1.15, WOOD * 1.5, 8)
            log(b, (s * 6.4, y, 10.5), (s * 2.9, y, 14.6 * k), 0.6, WOOD * 1.9, 6)
        log(b, (-9.6, y, 15.8 * k), (9.6, y, 15.8 * k), 1.25, WOOD * 1.3, 8)
    for i in range(9):
        b.box((-8.4 + 2.1 * i, -5.0, 16.2), (1.95, 8.2, 0.7), WOOD * b.rng.uniform(1.2, 2.2), pattern=3, bottom=True)
    cut(b, [(-6.4, 17.6), (6.4, 17.3), (6.6, 21.4), (-6.2, 21.7)], -8.0, -7.5, WOOD * 2.0, pattern=33, id=3)       # a board with two crossed tools
    for s in (-1, 1):
        with b.put(0.6 * s, -8.3, 19.0, 0, 0, 0.85 * s, 0.55):
            with b.put(0, 0, -3.6):
                pick(b)
    for s in (-1, 1):
        log(b, (s * 4.6, -7.4, 14.9), (s * 4.6, -7.4, 13.6), 0.1, IRON, 4)
        lantern(b, s * 4.6, -7.9, 10.2, 1.0)
    with b.put(0, 0, 0.35):
        rails(b, (0, -18.5), (0, -2.5), 4.2, 9)
    cart(b, 0, -13.6, math.pi / 2 + 0.0, "gold", TEAL * 1.1, 0.35)
    for x, y, s, c in ((14, -7, 2.4, 1.5), (18, -8.2, 1.9, 1.7), (16.0, -10.0, 1.4, 1.4), (15.6, -7.6, 1.7, 1.9), (-30, -9.5, 2.6, 1.3)):
        rock(b, x, y, s, c)
    rock(b, 15.8, -7.8, 1.6, 1.9, 3.0)
    man(b, 9.6, -11.8, 0.5, 0.7, MUSTARD, hat="helm", arms=(0.5, 1.2), big=1.15)
    man(b, -11.2, -12.0, 0.5, -0.5, TEAL * 1.6, hat="helm", arms=(0.8, 0.3), big=1.15)
    with b.put(-20.5, -10.5, 0.4, 0.4):
        crate(b, 0, 0, 0, 4.2)
        crate(b, 0.4, 0.2, 4.2, 3.0, 0.5, 1.3)
    for s, z in ((-22, 34), (24, 27)):
        tuft(b, s, 4, 4.5, 10, GREEN * 1.5, z - 2.0)
    P_ = np.array((-6.0, 5.0, 43.5))
    log(b, P_, P_ + (0, 0, 9), 0.25, WOOD, 5)
    cloth(b, P_ + (0, 0, 8.8), (-1, -0.2, 0), 8, 2.8, (MUSTARD, BLACK * 3), 0.6, 6)


def basalt_steps(b):
    """Columns of basalt like the pipes of an organ around a small pool of lava that lights them from below"""
    ground(b, 44, 19, 0.5, 0.15)
    R, r, best, pool = 3.25, b.rng, (0, 0, 0), (4.5, -8.0)

    def column(x, y, h, q, tone, moss=False):
        first = len(b.v)
        P.column(b, x, y, 0, h, q, tone)
        for v in b.v[first:]:
            z = v["pos"][:, 2] / 32767 * b.extent
            c = (v["color"][:, :3] / 255.0) ** 2
            up = v["normal"][:, 2] > 60
            c = np.where(up[:, None], np.minimum(c * (1.0, 1.0, 0.95), 0.60), c * (0.94, 1.0, 0.98))
            if moss:                                                             # green on top, and it runs down a little
                c = np.where(up[:, None], np.array((0.17, 0.30, 0.06)) * r.uniform(0.85, 1.25), c)
                c = np.where(~up[:, None] & (z > 0)[:, None], c * (0.90, 1.12, 0.74), c)
            v["color"][:, :3] = np.round(np.sqrt(np.clip(c, 0, 1)) * 255)
            p = v["pos"][:, :3] / 32767 * b.extent
            way = np.stack([pool[0] - p[:, 0], pool[1] - p[:, 1], 2.0 - z], 1)
            far = np.linalg.norm(way, axis=1)
            face = np.clip((way * v["normal"][:, :3] / 127).sum(1) / (far + 1e-6), 0, 1) * 0.8 + 0.2
            v["light"][:, :3] += (face / (1 + (far / 17.0) ** 2))[:, None] * np.array((4.2, 1.45, 0.34)) + np.array((0.10, 0.085, 0.07))
    for j in range(7):
        for i in range(-8, 9):
            x, y = (i + 0.5 * (j % 2)) * R * 1.74, 14.5 - 1.51 * R * j
            u = x / 42
            back = max((y + 14.5) / 29, 0.0)
            h = 50 * math.exp(-((u + 0.38) / 0.30) ** 2) * back + 33 * math.exp(-((u - 0.62) / 0.24) ** 2) * back ** 0.9 + 9.0 * back + 1.2 * math.sin(i * 2.1 + j * 1.3)
            if y < -3 and -0.28 < u < 0.52 or h < 2.4:
                continue
            h = min(h * r.choice((0.62, 0.80, 0.92, 1.0, 1.08)), 51.5)
            if abs(x - 4.5) < 4.5 and y < 6:                                      # the lava comes over these
                h = 11.0 + 0.5 * y
            best = max(best, (h, x, y))
            column(x, y, h, R * 0.985, r.uniform(1.7, 3.1), h < 38 and r.random() < 0.42)
    h, x, y = best                                                               # somebody has climbed the highest one and put a flag there
    log(b, (x + 1.4, y, h - 0.5), (x + 1.4, y, h + 9.5), 0.22, WOOD * 1.3, 5)
    cloth(b, (x + 1.4, y, h + 9.3), (1, -0.2, 0), 7.5, 2.8, (MUSTARD, CREAM, MUSTARD), 0.6, 6)
    patch(b, 13.5, 6.4, 1.6, lambda x, y, t: code(0.3, -9 + 13 * t ** 3), pool, 5, 26, pattern=30, id=0)
    X = np.array([[(4.5 + 0.35 * math.sin(k) + q * w, y_ - 0.7 * (1 - q * q), z_) for q in np.linspace(-1, 1, 9)] for k, (y_, z_, w) in enumerate(((3.0, 12.9, 2.2), (-2.6, 12.0, 2.4), (-3.7, 10.8, 2.5), (-4.0, 7.0, 2.3), (-4.3, 3.6, 2.8), (-5.4, 1.7, 3.8), (-7.5, 1.6, 4.4)))])
    sheet(b, X, (0.05, 0.03, 0.02), (0, -1, 0.4), pattern=31, id=0, rough=0.9)
    for i in range(18):
        a = i * TAU / 18
        column(pool[0] + 14.6 * math.cos(a), pool[1] + 7.4 * math.sin(a), r.uniform(1.5, 3.6) if math.sin(a) > -0.3 else r.uniform(0.7, 1.7), 1.9, r.uniform(2.0, 3.0), i % 5 == 0)
    for x, y, z, h in ((22, -6, 0.3, 5), (-34, -7, 0.3, 5), (-10, -13, 0.3, 4), (33, -10, 0.3, 4), (-24, -9, 0.3, 4)):
        tuft(b, x, y, h, 12, GREEN * 1.8, z)
    man(b, 24.8, -9.6, 0.4, -1.3 + math.pi, MUSTARD, arms=(0.4, 1.5), big=1.1)


def lava_cliff(b):
    """A wall of rock with a fall of lava into a pool"""
    n = 44
    patch(b, 41, 18.5, 0.5, lambda x, y, t: code(0.3, 1.1 * (np.sqrt(((x - 1) / 1.9) ** 2 + ((y + 7.5) / 0.62) ** 2) - 8.6)), rings=8, n=n, pattern=30, id=0)
    crag(b, -20, 6.5, 19, 10.5, 44, 0.55, 22, 12, 0.35)
    crag(b, 21, 7, 17, 10, 52, 0.42, 22, 12, 0.20)
    crag(b, 0.5, 12, 15, 5.5, 36.5, 0.8, 16, 8, 0.3, hot=lambda t: 8 + 16 * (1 - t))
    crag(b, -34, -1, 7.5, 6.5, 19, 0.5, 13, 8, 0.1)
    crag(b, 34, -1.5, 7, 6, 15, 0.55, 13, 7, 0.45)
    crag(b, -10.5, -1.5, 4.6, 4.4, 13, 0.6, 12, 7, 0.2, hot=lambda t: 5 + 26 * t)
    crag(b, 12.5, -2, 5.0, 4.4, 10.5, 0.6, 12, 7, 0.2, hot=lambda t: 5 + 26 * t)
    way = np.array([(13, 37.6), (8, 37.6), (5.4, 37.0), (3.6, 34.8), (2.8, 30), (2.2, 22.5), (0.4, 20.5), (-1.6, 19.6), (-2.8, 17), (-3.2, 10), (-3.8, 4), (-5.2, 1.1), (-8.5, 0.75)])
    s = np.linspace(-1, 1, 15)
    X = np.array([[(0.5 + 0.6 * math.sin(k * 0.9) + q * (4.6 + 0.42 * k + 0.6 * math.sin(k * 1.7)), y - 1.3 * (1 - q * q) + 0.45 * math.sin(q * 9 + k * 0.5), z - 0.8 * abs(q) ** 3 * (k < 11)) for q in s] for k, (y, z) in enumerate(way)])
    sheet(b, X, (0.05, 0.03, 0.02), (0, -1, 0.4), pattern=31, id=0, rough=0.9)
    for _ in range(12):
        a = b.rng.uniform(math.pi, TAU)
        rock(b, 1 + 19 * math.cos(a) * b.rng.uniform(0.95, 1.2), -7 + 7.0 * math.sin(a), b.rng.uniform(1.0, 2.2), 0.8)
    for x, y, z, s_ in ((3, -9, 0.9, 1.3), (-5.5, -7.5, 0.8, 1.7)):
        rock(b, x, y, s_, 0.5, z)
    with b.put(32, -11, 0.4, 0.15, 0, 0, 0.5):
        P.warning(b, math.pi / 2, 0.0, 0)


def winding_tower(b):
    """The tower with the big wheels over the shaft, a shed and a heap of ore"""
    ground(b, 44, 17, 0.6, 0.25)
    WD = WOOD * 1.25
    x0, top = -14.0, 46.0
    for u in (-1, 1):
        for v in (-1, 1):
            log(b, (x0 + u * 9.5, 2 + v * 7.5, 0), (x0 + u * 3.6, 2 + v * 4.0, top), 0.95, WD, 7, 0.75)
    for k in range(4):
        z0, z1 = 1 + 45 * k / 4, 1 + 45 * (k + 1) / 4
        f = lambda u, v, z: (x0 + u * (9.5 - 5.9 * z / top), 2 + v * (7.5 - 3.5 * z / top), z)
        for (u, v), (p, q) in zip(((-1, -1), (1, -1), (1, 1), (-1, 1)), ((1, -1), (1, 1), (-1, 1), (-1, -1))):
            b.bar(f(u, v, z0), f(p, q, z1), 0.42, WOOD * 1.8, 5, pattern=3)
            if v < 0 and q < 0:
                b.bar(f(p, q, z0), f(u, v, z1), 0.42, WOOD * 1.8, 5, pattern=3)
            b.bar(f(u, v, z1), f(p, q, z1), 0.55, WD, 5, pattern=3)
    b.box((x0, 2, top), (10.5, 11, 0.9), WOOD * 1.7, pattern=3, bottom=True)
    for y in (-0.6, 4.6):                                                         # the wheels
        a = np.linspace(0, TAU, 21)
        c = np.array((x0 + 0.5, y, top + 6.6))
        tube(b, [c + (5.6 * math.cos(q), 0, 5.6 * math.sin(q)) for q in a], 0.55, RUST * 1.9, 5, False, metal=0.3, rough=0.5)
        for i in range(5):
            w = np.array((math.cos(i * math.pi / 5), 0, math.sin(i * math.pi / 5))) * 5.4
            b.bar(c - w, c + w, 0.24, RUST * 1.6, 4)
        b.bar(c - (0, 0.8, 0), c + (0, 0.8, 0), 1.0, IRON * 3, 8, metal=0.9, rough=0.4)
    for y in (-2.2, 2.0, 6.2):
        for s in (-1, 1):
            log(b, (x0 + 0.5 + 4.2 * s, y, top + 0.8), (x0 + 0.5, y, top + 7.0), 0.5, WD, 5)
    for y in (-0.6, 4.6):                                                         # ropes to the house with the engine, and down the shaft
        b.bar((x0 + 2.5, y, top + 11.8), (24, y, 15.5), 0.18, IRON * 3, 4, metal=1.0)
        b.bar((x0 - 5.0, y, top + 6.0), (x0 - 4.0, y, 3), 0.18, IRON * 3, 4, metal=1.0)
    for s in (-1, 1):
        log(b, (x0 + 3.6, 2 + 4.0 * s, top - 2), (10.5, 2 + 5.5 * s, 0), 0.8, WD, 6)
    hut(b, 27.5, 3.5, 0.4, 23, 15, 13.0, 0.0, RUST * 1.3, tuple(TEAL * 1.35), 1.0, 0.24, (-0.30, -0.06), 0.5)
    tube(b, [(35, 7, 14), (35, 7, 27)], 1.1, IRON * 4, 9, metal=0.7, rough=0.5)
    b.lathe((35, 7, 27), [(1.9, 0), (0, 1.4)], IRON * 5, 9, metal=0.7)
    b.box((x0, 2, 0.4), (13, 10, 2.2), STONE, pattern=4)                              # the mouth of the shaft with its cage
    b.box((x0 - 3.2, -1.0, 2.6), (4.6, 3.6, 7.0), IRON * 2.2, metal=0.6, rough=0.5)
    b.box((x0 - 3.2, -2.9, 3.2), (3.4, 0.2, 5.4), (0.9, 0.42, 0.10), pattern=255)
    for i in range(4):
        b.box((x0 - 4.7 + 1.0 * i, -3.1, 3.2), (0.22, 0.22, 5.4), IRON, metal=0.8)
    t, a = np.meshgrid(np.linspace(0, 1, 6), np.linspace(0, TAU, 19), indexing="ij")          # the heap
    q = (1 - t) * (1 + 0.16 * np.sin(3 * a + 1) + 0.10 * np.sin(7 * a))
    sheet(b, np.stack([-36 + 8.6 * q * np.cos(a), -2 + 8 * q * np.sin(a), 10.5 * t ** 0.8], 2), (0.42, 0.25, 0.07), (0, 0, 1), pattern=22, rough=0.95)
    for i in range(9):
        rock(b, -36 + b.rng.uniform(-9, 9), -9.4 + b.rng.uniform(-2, 1.5), b.rng.uniform(0.8, 1.6), 1.0, n=6, color=(0.44, 0.26, 0.07))
    with b.put(0, 0, 0.3):
        rails(b, (-26, -10), (14, -10), 4.2, 13)
    cart(b, -8, -10, 0, "gold", MUSTARD * 0.9, 0.3)
    man(b, 0.6, -10.2, 0.6, 1.5, TEAL * 1.6, hat="helm", arms=(1.0, 1.0), big=1.15)
    man(b, 20, -8.6, 0.5, -0.4, MUSTARD, hat="helm", arms=(0.4, 1.0), big=1.15)


def hot_springs(b):
    """LOW: terraces of chalk with warm water, people bathe"""
    sandy(b, 43, 18.5, 0.6, 1.15)
    r = b.rng
    pools = [(0, 9.5, 12, 6.4, 12.5), (-15, 8, 9, 6, 9.6), (14.5, 7.5, 9, 6, 9.0), (-3.5, 1.5, 10.5, 6, 7.0), (-24.5, 2.0, 9, 6.2, 5.6), (11.5, -0.5, 8.6, 5.4, 4.9), (25, 2.5, 9.2, 6.4, 5.4), (-12.5, -5.5, 10, 6, 3.6), (4, -8.5, 9.6, 5.4, 2.5), (-29, -7.5, 8, 5, 2.2), (22.5, -7.5, 9, 5.4, 2.3)]
    chalk = np.array([(0.52, 0.27, 0.09), (0.78, 0.52, 0.24), (0.90, 0.80, 0.60), (0.92, 0.85, 0.68), (0.36, 0.60, 0.50)])
    for k, (x, y, a_, b_, h) in enumerate(pools):
        a = np.linspace(0, TAU, 23)
        lobe = 1 + 0.07 * np.sin(5 * a + k) + 0.045 * np.sin(9 * a + 2 * k)
        rib = 0.022 * np.sin(11 * a + k)
        X = np.stack([np.stack([x + a_ * (w * lobe + e * rib) * np.cos(a), y + b_ * (w * lobe + e * rib) * np.sin(a), 0 * a + z], 1) for w, z, e in ((1.16, -0.2, 2.0), (1.10, h * 0.55, 2.0), (1.05, h, 0.5), (0.96, h - 0.05, 0), (0.93, h - 0.7, 0))])
        sheet(b, X, np.repeat(chalk[:, None], 23, 1) * r.uniform(0.92, 1.06), pattern=3, rough=0.65)
        c = np.array((0.03, 0.42, 0.43)) * r.uniform(0.8, 1.25)
        Q = X[-1][:-1] + (0, 0, 0.35)
        m = Q.mean(0)
        N = np.tile((0, 0, 1.0), (len(Q) + 2, 1))
        b.add(np.vstack([m, Q, Q[:1]]), N, [(0, i + 1, i + 2) for i in range(len(Q))], np.vstack([c * 0.55, np.tile(c * 1.35, (len(Q) + 1, 1))]), rough=0.04, coat=1.0, shade=1.0)
        if k < 9:                                                                # a thin veil of water over its lip
            w = -math.pi / 2 + r.uniform(-0.5, 0.5)
            for d in (-0.16, 0.0, 0.15):
                e, f = w + d, w + d + 0.09
                p = lambda t, z, u: (x + a_ * u * math.cos(t), y + b_ * u * math.sin(t), z)
                b.quad([p(e, max(h - 2.8, 0.3), 1.19), p(f, max(h - 2.8, 0.3), 1.19), p(f, h + 0.05, 1.10), p(e, h + 0.05, 1.10)], (0.66, 0.84, 0.82), rough=0.1, coat=1.0, shade=1.0)
    for x, y, z, s in ((-3.5, 1.0, 6.7, 0.2), (-14.5, -5.8, 3.2, 0.6), (-10.0, -5.0, 3.2, -0.5), (12, -1.0, 4.5, 0.1)):
        with b.put(x, y, z - 2.6, s):
            b.lathe((0, 0, 2.2), [(0.62, 0), (0.86, 1.6), (0.72, 1.95), (0.26, 2.15), (0.25, 2.4)], (0.42, 0.22, 0.13), 8, squash=0.68)
            b.ball((0, 0, 5.0), 0.55, (0.42, 0.22, 0.13), 8)
            b.ball((0, 0.12, 5.2), 0.56, (0.03, 0.02, 0.015), 7)
    man(b, 31.5, -12.5, 0.6, 0.5, CREAM, hat=None, arms=(0.5, 0.9), big=1.1)
    for i in range(5):                                                            # slabs, a bench, lamps and stones
        b.box((29 + 1.6 * i, -13.6 + 1.9 * i, 0.4), (3.6, 1.7, 0.45), STONE * 1.3, 0.25 * i, pattern=4)
    b.box((-20, -13.6, 2.0), (7, 1.9, 0.5), WOOD * 1.9, pattern=3, bottom=True)
    for x in (-22.6, -17.4):
        b.box((x, -13.6, 0.4), (0.6, 1.6, 1.6), WOOD, pattern=3)
    lamp_post(b, -36, -11, 12, 1, 1.1)
    lamp_post(b, 37.5, -5, 12, -1, 1.1)
    for x, y, s in ((-39, 1, 3.0), (-36, 6, 2.2), (38, 5, 3.2), (33, 10, 2.4), (-26, 12, 2.6), (10, -14.5, 1.5), (-9, -13.5, 1.3)):
        rock(b, x, y, s, 1.4)
    for x, y, h in ((-34, -3, 5), (35, 0.5, 5), (-23, 10, 6), (24, 11, 6), (15, -13.5, 3.4)):
        tuft(b, x, y, h, 11, GREEN * 2.0)


def stone_garden(b):
    """LOW: raked ash around old stones, a bent tree, a lamp of stone, a wall behind"""
    patch(b, 42, 18, 0.5, lambda x, y, t: np.array((0.20, 0.17, 0.155)) * (0.85 + 0.3 * P.cloud(x / 7, y / 7, 5, 3))[..., None], pattern=3, rings=4, n=36)
    light = np.array((0.34, 0.29, 0.25))
    for x, y, n, s in ((-20, -4, 3, 4.6), (6, -6, 2, 3.4), (25, 0, 3, 5.0)):
        for i in range(n):
            q = s + 1.55 * (i + 1)
            b.lathe((x, y, 0.42), [(q - 0.5, 0), (q, 0.42), (q + 0.5, 0)], light * (1.0 if i % 2 else 0.86), 22, squash=0.62, pattern=3, rough=0.95, shade=1.0)
    for x, y, rx, h, t in ((-21.5, -3.6, 2.6, 13.5, 0.55), (-17.2, -4.6, 2.0, 7.5, 0.6), (-20.6, -5.6, 1.5, 3.6, 0.7), (6, -6, 2.6, 4.6, 0.75), (24, 0.4, 3.0, 9.0, 0.6), (27.6, -0.4, 1.8, 5.2, 0.65)):
        crag(b, x, y, rx, rx * 0.8, h, t, 11, 7, 0.3, lean=(b.rng.uniform(-0.1, 0.1), 0), stone=STONE * b.rng.uniform(1.0, 1.5))
    blocks(b, -38, 38, 15, 0.2, 7.6, 2.4, (5.8, 2.5), STONE * 1.15)                       # the wall with a little roof
    for v in (-1, 1):
        for i in range(19):
            p, q = -39 + 78 * i / 19, -39 + 78 * (i + 1) / 19
            b.quad([(p, 15 + v * 2.9, 7.6), (q, 15 + v * 2.9, 7.6), (q, 15, 10.2), (p, 15, 10.2)][::-v], TEAL * (1.2 if i % 2 else 0.95), pattern=3, rough=0.6, shade=1.0)
    log(b, (-39.3, 15, 10.2), (39.3, 15, 10.2), 0.5, TEAL * 0.9, 6)
    patch(b, 11, 6.5, lambda x, y, t: 1.7 * (1 - t * t), lambda x, y, t: GREEN * 1.3 * (0.7 + 0.6 * P.cloud(x / 3, y / 3, 4, 3))[..., None], (-1.5, 6.5), 4, 24, pattern=22)
    trunk = np.array([(-3, 6.5, 0.8), (-2.2, 6.4, 4.0), (0.5, 6.2, 6.6), (2.8, 6.2, 9.2), (2.0, 6.3, 12.4), (-0.6, 6.3, 14.8)])
    tube(b, trunk, [1.5, 1.15, 0.95, 0.8, 0.55, 0.3], WOOD * 0.9, 8, pattern=3)
    for p, q in ((trunk[2], (7.5, 5.4, 8.4)), (trunk[3], (8.6, 6.8, 13.0)), (trunk[4], (-5.6, 5.8, 12.0)), (trunk[1], (-7.2, 6.4, 6.6))):
        log(b, p, q, 0.5, WOOD * 0.9, 5, 0.25)
        b.ball(np.array(q) + (0, 0, 0.8), 3.6, (0.05, 0.17, 0.05), 12, squash=0.42, bumps=0.2, pattern=21, rough=0.9)
    b.ball((-1.0, 6.3, 16.4), 4.3, (0.06, 0.20, 0.05), 12, squash=0.48, bumps=0.2, pattern=21, rough=0.9)
    for x, y, s in ((15.5, -8.5, 1.0), (-34, 4, 1.25)):                                 # lamps of stone
        with b.put(x, y, 0.4, big=s):
            b.lathe((0, 0, 0), [(1.8, 0), (1.5, 1.0), (0.75, 1.4), (0.7, 5.2), (1.7, 5.9), (1.7, 6.5), (0, 6.5)], STONE * 1.2, 6, smooth=False, pattern=4)
            b.box((0, 0, 6.5), (1.8, 1.8, 1.9), (3.6, 1.9, 0.55), pattern=255)
            for u in (-1, 1):
                for v in (-1, 1):
                    b.box((u * 1.0, v * 1.0, 6.5), (0.5, 0.5, 1.9), STONE * 1.1, pattern=4)
            b.lathe((0, 0, 8.3), [(2.9, 0), (1.4, 1.2), (0.4, 1.7), (0.5, 2.3), (0, 2.8)], STONE * 1.35, 6, smooth=False, pattern=4)
    for i in range(8):
        b.box((-8.0 + 5.6 * i, -13.4 + 1.5 * math.sin(i * 0.9), 0.35), (4.2, 3.4, 0.75), STONE * b.rng.uniform(1.1, 1.6), b.rng.uniform(-0.3, 0.3), taper=0.93, pattern=22)
    man(b, 13.5, -11.5, 1.0, 2.2, TEAL * 1.6, arms=(1.1, 1.1), big=1.1)
    log(b, (12.0, -10.0, 4.0), (9.0, -7.8, 0.7), 0.14, WOOD * 2, 4)


def terrace_fields(b):
    """LOW: fields between walls of loose stones, the black earth is rich here"""
    ground(b, 44, 18.5, 0.6, 0.3)
    earth = np.array((0.075, 0.045, 0.030))
    r = b.rng
    levels = [(-10.5, 1.8, 40), (0.0, 5.0, 36), (10.0, 8.4, 30)]
    for k, (y, h, w) in enumerate(levels):
        wall = lambda x, w=w, y=y: y - 4.6 + 2.2 * (x / w) ** 2
        xs = np.linspace(-w, w, 19)
        for u, v in zip(xs, xs[1:]):                                              # the wall follows the hill
            low = h - 3.4 if k else 0
            a = math.atan2(wall(v) - wall(u), v - u)
            for j in range(2):
                z = low + (h - low) * j / 2
                b.box(((u + v) / 2 + 0.6 * j, wall((u + v) / 2) - 0.2 + r.uniform(-0.25, 0.25), z), ((v - u) * 1.02, 1.8, (h - low) / 2 + 0.25), STONE * r.uniform(1.1, 1.9), a + r.uniform(-0.05, 0.05), pattern=4)
        X = np.array([[(x, wall(x) + q * (8.8 - 2.0 * (x / w) ** 2), h - 0.1 + 0.15 * math.sin(x)) for x in xs] for q in (0, 0.5, 1.0)])
        sheet(b, X, earth, (0, 0, 1), pattern=22, rough=0.95, shade=1.0)
        for s in (-1, 1):
            b.quad([(s * w, wall(s * w), -0.3), (s * w, wall(s * w) + 7, -0.3), (s * w, wall(s * w) + 7, h), (s * w, wall(s * w), h)], STONE * 0.8, pattern=22)
        for row in range(2):
            for i in range(15 - 2 * k):
                x = -w + 3.5 + (2 * w - 7) * i / (14 - 2 * k)
                if k == 1 and abs(x) < 4.5:
                    continue
                y_ = wall(x) + 2.6 + 3.2 * row
                if k == 0:                                                       # round cabbages
                    b.ball((x, y_, h + 0.7), 1.25, np.array((0.13, 0.30, 0.06)) * r.uniform(0.8, 1.3), 6, squash=0.75, bumps=0.25, pattern=21)
                elif k == 1:
                    tuft(b, x, y_, r.uniform(3.6, 4.6), 5, (0.20, 0.36, 0.05), h)
                else:                                                            # corn that is ripe
                    tuft(b, x, y_, r.uniform(5.0, 6.4), 5, (0.62, 0.40, 0.08), h)
    for i in range(5):
        b.box((0, -5.4 + 1.0 * i - 1.0, 1.8 + 0.65 * i), (5.0, 1.6, 0.7), STONE * 1.4, pattern=4)
    with b.put(14.5, 1.5, 5.0, 0.25):                                                # a figure of straw that scares birds
        log(b, (0, 0, 0), (0, 0, 9.5), 0.3, WOOD * 1.5, 5)
        log(b, (-3.6, 0, 6.6), (3.6, 0, 6.9), 0.25, WOOD * 1.5, 5)
        b.lathe((0, 0, 3.6), [(1.7, 0), (1.2, 1.8), (1.1, 3.4), (0.4, 3.9)], RUST * 1.7, 8, squash=0.6)
        for s in (-1, 1):
            tuft(b, 3.5 * s, 0, 1.4, 6, DRY, 6.3)
        b.ball((0, 0, 8.6), 1.05, (0.56, 0.40, 0.18), 8)
        b.lathe((0, 0, 9.2), [(2.3, 0), (1.1, 0.25), (0.9, 1.3), (0, 1.6)], WOOD * 1.2, 9)
    man(b, -12, -9.0, 1.8, 0.8, TEAL * 1.6, arms=(0.9, 0.9), big=1.15)
    log(b, (-13.6, -11.2, 2.0), (-11.4, -9.4, 7.4), 0.16, WOOD * 1.8, 4)
    man(b, 21, 10.8, 8.4, -0.3, CREAM * 0.8, arms=(0.9, 0.5), big=1.15)
    with b.put(-24, 13.5, 8.4):                                                      # a wheel that lifts water with the wind
        for s in (-1, 1):
            log(b, (s * 2.2, 0, 0), (0, 0, 9.6), 0.3, WOOD * 1.4, 5)
        for i in range(8):
            a = i * TAU / 8 + 0.2
            c, d = np.array((math.cos(a), 0, math.sin(a))), np.array((-math.sin(a), 0, math.cos(a)))
            p = np.array((0, -0.9, 9.6))
            b.quad([p + c * 0.8 - d * 0.2, p + c * 3.9 - d * 0.9, p + c * 3.9 + d * 0.9 - (0, 0.5, 0), p + c * 0.8 + d * 0.2], CREAM if i % 2 else RUST * 1.8, shade=1.0)
        b.bar((0, -1.2, 9.6), (0, 0.8, 9.6), 0.5, IRON * 3, 6)


def lava_brook(b):
    """LOW: a stream of lava comes down a slope, a small bridge goes over it, people look"""
    m, n = 17, 43
    v, u = np.meshgrid(np.linspace(-1, 1, m), np.linspace(-1, 1, n), indexing="ij")
    x = 43 * u * (1 - 0.10 * v ** 4) * (1 + 0.05 * P.noise(v * 3, u * 0 + 2, 3))
    y = 17 * v * (1 - 0.16 * u ** 4) * (1 + 0.16 * (P.noise(u * 5, v * 0 + 1, 4) - 0.5))
    mid = lambda y: -4 + 6.5 * np.sin(y / 7.5 + 0.6)
    slope = lambda y: 0.7 + 10.5 * np.clip((y + 15) / 32, 0, 1) ** 1.15
    d = np.abs(x - mid(y)) / np.sqrt(1 + (0.87 * np.cos(y / 7.5 + 0.6)) ** 2) - 4.6 - 1.2 * np.sin(y / 5) - 2.5 * np.clip((-6 - y) / 8, 0, 1)
    edge = np.clip(np.minimum(1 - np.abs(u), 1 - np.abs(v)) / 0.10, 0, 1)
    side = 1 - 0.62 * P.step(0.55, 1.0, np.abs(u))
    z = np.where(edge > 0, 0.3 + slope(y) * side * edge ** 0.5 + (2.2 * P.step(-0.5, 4.5, d) + 1.8 * P.cloud(x / 7, y / 7, 3, 3) * P.step(1, 7, d)) * edge, -0.3)
    sheet(b, np.stack([x, y, z], 2), code(0.30 + 0.35 * P.cloud(x / 9, y / 9, 5, 3), d * 3.0), (0, 0, 1), pattern=30, id=0, rough=0.88, shade=1.1)
    y0 = -1.0
    x0, h0 = float(mid(y0)), float(slope(y0)) + 2.4
    at = lambda t, s, h=0.0: np.array((x0 - 13 + 26 * t, y0 + s, h0 + 4.2 * math.sin(math.pi * t) + h))
    for i in range(15):
        p, q = at(i / 15, 0), at((i + 0.9) / 15, 0)
        c = WOOD * b.rng.uniform(1.3, 2.2)
        b.quad([p - (0, 2.8, 0), q - (0, 2.8, 0), q + (0, 2.8, 0), p + (0, 2.8, 0)], c, pattern=3, rough=0.85, shade=1.0)
        b.quad([p - (0, 2.9, 0.7), q - (0, 2.9, 0.7), q - (0, 2.9, 0), p - (0, 2.9, 0)], c * 0.8, pattern=3)
    for s in (-2.8, 2.8):
        tube(b, [at(t, s, -0.9) for t in np.linspace(0, 1, 9)], 0.6, WOOD * 1.1, 6, pattern=3)
        tube(b, [at(t, s, 3.6) for t in np.linspace(0, 1, 9)], 0.38, RUST * 1.9, 6, pattern=3)
        for t in np.linspace(0, 1, 7):
            log(b, at(t, s, -0.9 - 2.2 * (abs(t - 0.5) > 0.45)), at(t, s, 4.1), 0.38, WOOD * 1.5, 6)
        for t in (0.0, 1.0):
            lantern(b, *(at(t, s, 4.1)), 0.85)
    man(b, *at(0.40, -0.6), 0.2, MUSTARD, arms=(0.5, 0.5), big=1.15)
    man(b, *at(0.62, -0.4), -0.4, TEAL * 1.7, arms=(1.6, 0.3), big=1.15)
    for x_, y_, s in ((-31, -8, 2.8), (-24, -11.0, 1.8), (19, -11, 2.4), (31, -4.5, 3.4), (-20, 8, 2.8), (15, 9, 2.6), (-36, 3, 2.4), (34, 8, 2.6), (12, -11.5, 1.5)):
        rock(b, x_, y_, s, 1.5, s * 0.3 + float(slope(y_)) * (0.6 if abs(x_) > 26 else 1.0) + 1.6)
    for x_, y_, h, w in ((-29, 9, 12, 3.8), (-23.5, 11, 7.5, 2.8), (27, 9, 10, 3.4)):
        crag(b, x_, y_, w, w * 0.9, h + 7, 0.3, 11, 8, 0.5, z=2.0)
    b.box((19, -7.0, 5.6), (7, 2, 0.5), WOOD * 1.9, 0.15, pattern=3, bottom=True)
    for q in (16.6, 21.4):
        b.box((q, -7.0 + 0.15 * (q - 19), 2.0), (0.6, 1.8, 3.7), STONE, 0.15, pattern=4)
    for x_, y_, h in ((25, -10, 4.0), (-33, -5, 4.5), (-17, -11, 3.6), (37, 1, 4.4)):
        tuft(b, x_, y_, h, 11, DRY, 1.4 + 0.5 * float(slope(y_)))


def foundry(b):
    """Where they melt the ore: a tall chimney, an oven that glows, a pan on a crane"""
    ground(b, 44, 17.5, 0.6, 0.2)
    brick = np.array((0.36, 0.13, 0.065))
    for j in range(17):                                                           # the chimney, course by course
        z, q = 3.05 * j, 6.4 - 0.19 * j
        b.lathe((-27, 6, z), [(q, 0), (q - 0.19, 3.05)], (brick if j % 5 else CREAM * 0.62) * b.rng.uniform(0.82, 1.15), 12, pattern=4, rough=0.9)
    b.lathe((-27, 6, 51.5), [(3.0, 0), (4.4, 1.2), (4.4, 3.0), (3.2, 3.0), (3.0, 1.5), (0, 1.5)], brick * 0.8, 14, smooth=False, pattern=4)
    fire(b, (-27, 6, 53), 1.8, 6)
    hole = lambda x, z: abs(x + 1.5) < 6.8 and z < 6.5 + math.sqrt(max(7.2 ** 2 - (x + 1.5) ** 2, 0))
    blocks(b, -21, 21, -2.5, 0, 21.5, 3.0, (5.6, 2.7), STONE * 0.95, hole)
    for s in (-1, 1):
        with b.put(s * 20.4, 6, 0, s * math.pi / 2):
            blocks(b, -8.5, 8.5, 0, 0, 21.5, 2.0, (5.8, 2.7), STONE * 0.85)
    b.box((0, 14, 0), (41, 1.5, 21.5), STONE * 0.7, pattern=4)
    arch(b, -1.5, -2.5, 6.5, 6.2, 2.2, 4.0, 9, brick * 1.5)
    for s in (-1, 1):
        b.box((-1.5 + 7.3 * s, -2.5, 0), (2.2, 4.0, 6.5), brick * 1.3, pattern=4)
    a = np.linspace(0, math.pi, 13)
    for q, y, c in ((1.0, 1.4, (0.9, 0.16, 0.015)), (0.80, 1.2, (2.4, 0.62, 0.06)), (0.55, 1.0, (4.6, 2.0, 0.35))):
        fan(b, [(-1.5 + 6.4 * q, y, 0.5), *[(-1.5 + 6.4 * q * math.cos(w), y, 6.2 * q + 6.4 * q * math.sin(w)) for w in a], (-1.5 - 6.4 * q, y, 0.5)], c, (0, -1, 0), pattern=255)
    for v in (-1, 1):                                                              # a roof of sheets, a ridge that lets the heat out
        for i in range(12):
            p, q = -23 + 46 * i / 12, -23 + 46 * (i + 1) / 12
            c = TEAL * (1.35 if i % 2 else 1.0) if (i + v) % 7 else RUST * 1.4
            b.quad([(p, 6 + v * 11.5, 20.6), (q, 6 + v * 11.5, 20.6), (q, 6 + v * 2.2, 28.2), (p, 6 + v * 2.2, 28.2)][::-v], c, pattern=3, rough=0.55, metal=0.2, shade=1.0)
            b.quad([(p, 6 + v * 3.6, 30.6), (q, 6 + v * 3.6, 30.6), (q, 6, 33.6), (p, 6, 33.6)][::-v], c * 0.9, pattern=3, rough=0.55, shade=1.0)
        b.quad([(-22, 6 + v * 2.4, 28), (22, 6 + v * 2.4, 28), (22, 6 + v * 2.4, 31), (-22, 6 + v * 2.4, 31)], (1.5, 0.55, 0.09), pattern=255)
    for i in range(13):
        b.box((-22 + 44 * i / 12, 3.4, 28), (0.7, 0.5, 3.0), IRON * 2)
    for s in (-1, 1):
        b.add([(s * 21, -4, 21), (s * 21, 16, 21), (s * 21, 6, 29.5)], np.tile((s, 0, 0.0), (3, 1)), [(0, 1, 2)], WOOD * 1.2, pattern=33, id=3)
    log(b, (15.5, -9.5, 0), (15.5, -9.5, 24), 0.8, IRON * 3.5, 8, metal=0.7, rough=0.5)              # the crane with the pan
    log(b, (18.5, -9.5, 22.0), (3.5, -9.5, 22.0), 0.6, IRON * 3.5, 6, metal=0.7, rough=0.5)
    log(b, (15.5, -9.5, 15.0), (8.0, -9.5, 21.6), 0.45, IRON * 3.5, 6, metal=0.7, rough=0.5)
    b.bar((5.5, -9.5, 22), (5.5, -9.5, 13.6), 0.16, IRON * 3, 4)
    with b.put(5.5, -9.5, 8.2, 0, 0, -0.22):
        b.lathe((0, 0, 0), [(1.7, 0), (2.5, 0.6), (3.0, 4.6), (2.7, 4.6), (2.6, 4.0), (0, 4.0)], IRON * 3, 12, metal=0.7, rough=0.5)
        fan(b, [(2.6 * math.cos(w), 2.6 * math.sin(w), 4.2) for w in np.linspace(0, TAU, 13)[:-1]], (5.0, 2.2, 0.36), (0, 0, 1), pattern=255)
        tube(b, [(3.0 * math.cos(w), 0, 4.0 + 2.6 * math.sin(w)) for w in np.linspace(0, math.pi, 8)], 0.25, IRON * 3, 5, metal=0.7)
    tube(b, [(2.6, -9.5, 12.0), (2.0, -9.5, 10.4), (1.8, -9.5, 6.0), (1.7, -9.5, 2.0)], [0.28, 0.5, 0.42, 0.4], (5.0, 2.0, 0.28), 6, False, pattern=255)
    for i in range(4):                                                             # bars that cool down
        x = 1.6 - 3.9 * i
        b.box((x, -9.5, 0.5), (3.2, 5.0, 1.5), IRON * 2.4, metal=0.6, rough=0.5)
        b.box((x, -9.5, 1.95), (2.3, 4.1, 0.12), ((5.0, 2.0, 0.3), (3.4, 0.85, 0.07), (1.7, 0.27, 0.02), (0.5, 0.05, 0.01))[i], pattern=255)
    man(b, -14, -8.0, 0.5, -1.2, MUSTARD, hat="helm", arms=(0.9, 1.1), big=1.15)
    man(b, 20.5, -10.0, 0.5, 1.4, RUST * 1.6, hat="helm", arms=(1.2, 1.2), big=1.15)
    t, a = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, TAU, 17), indexing="ij")
    q = (1 - t) * (1 + 0.16 * np.sin(3 * a) + 0.10 * np.sin(7 * a))
    sheet(b, np.stack([33 + 8.6 * q * np.cos(a), 1 + 9 * q * np.sin(a), 8.5 * t ** 0.75], 2), (0.085, 0.075, 0.075), (0, 0, 1), pattern=22, rough=0.8)
    cart(b, 31.5, -11, 0.15, "ore", MUSTARD * 0.9, 0.4)


def stone_guardian(b):
    """A face as high as a house, cut out of the rock long ago; one walks in through its mouth"""
    ground(b, 38, 18.5, 0.6, 0.45)
    s_ = STONE * (1.42, 1.22, 1.02)
    crag(b, -21, 8, 14, 9.5, 37, 0.5, 20, 11, 0.4)
    crag(b, 22, 8.5, 13, 9, 27, 0.55, 18, 9, 0.25)
    k = dict(pattern=4, rough=0.9)
    b.box((0, 5, 0), (28, 15, 19), s_ * 0.92, taper=1.08, **k)
    b.box((0, 5, 19), (30, 16, 17), s_ * 1.0, taper=0.92, **k)
    for u in (-1, 1):
        b.box((u * 6.6, -3.1, 21.2), (7.2, 1.0, 6.4), BLACK * 2)                            # eyes, deep, with a fire in each
        shine(b, u * 6.4, -3.75, 23.8, 3.0, 2.3, (4.2, 1.35, 0.14))
        cut(b, [(u * 3.0, 24.4), (u * 10.2, 25.4), (u * 10.4, 28.2), (u * 3.0, 28.2)], -5.0, -2.8, s_ * 1.05, **k)          # heavy lids
        cut(b, [(u * 1.9, 27.4), (u * 12.2, 29.0), (u * 12.6, 33.2), (u * 1.9, 32.0)], -7.0, -2.0, s_ * 1.22, **k)          # brows
        cut(b, [(u * 3.0, 17.0), (u * 11.6, 16.0), (u * 12.8, 21.4), (u * 3.4, 21.6)], -5.6, -2.0, s_ * 1.12, **k)          # cheeks
        b.box((u * 16.6, 3.5, 12.5), (4.2, 6.0, 16.5), s_ * 1.05, taper=0.9, **k)                                      # ears with rings
        b.lathe((u * 16.6, 0.2, 9.4), [(2.0, 0), (2.5, 0.9), (2.0, 1.8), (1.3, 0.9), (2.0, 0)], MUSTARD * 0.9, 12, metal=0.5, rough=0.4)
        b.box((u * 9.6, -4.4, 2.0), (4.6, 4.2, 13.4), s_ * 1.02, taper=0.94, **k)                                     # the jaw beside the mouth
        for j in range(3):
            b.box((u * 12.7, -2.75, 23.0 - 2.2 * j), (3.0, 0.5, 0.8), TEAL * 1.6)
    cut(b, [(-2.7, 14.8), (2.7, 14.8), (3.2, 17.2), (1.7, 30.5), (-1.7, 30.5), (-3.2, 17.2)], -8.4, -2.0, s_ * 1.3, **k)       # nose
    cut(b, [(-9.4, 13.2), (9.4, 13.2), (7.6, 16.0), (0, 14.8), (-7.6, 16.0)], -6.8, -2.0, s_ * 1.05, **k)
    b.box((0, -2.7, 1.6), (15.0, 0.6, 12.0), BLACK)
    shine(b, 0, -3.1, 6.0, 6.9, 6.2, (1.5, 0.50, 0.08), floor=1.8)
    fire(b, (0, -3.6, 3.2), 1.3, 5)
    for i in range(6):                                                                       # teeth
        b.box((-5.9 + 2.36 * i, -5.4, 10.6), (2.0, 1.6, 2.7), CREAM * 0.85, taper=1.25, pattern=4, bottom=True)
    for i in range(5):
        b.box((0, -7.5 - 0.0 * i - (4 - i) * 0.95, 0.4 + 0.75 * i), (17 - 0.6 * i, 9.0, 0.8), s_ * b.rng.uniform(1.0, 1.25), pattern=4)
    z = 36.0
    for i, (w, h) in enumerate(((33, 3.0), (29, 4.4), (22, 4.4), (14, 4.6))):                      # the crown
        b.box((0, 4.5, z), (w, 16 - 2.4 * i, h), s_ * (1.25 if i % 2 == 0 else 0.95), taper=0.95, bottom=True, pattern=4)
        if i in (1, 2):
            for x in np.linspace(-w / 2 + 2.6, w / 2 - 2.6, 6 - i):
                b.box((x, 4.5 - (16 - 2.4 * i) / 2 - 0.3, z + 0.9), (2.3, 0.8, 2.5), TEAL * 1.5 if i == 1 else MUSTARD * 0.8, pattern=4)
        z += h
    for u in (-1, 1):
        b.box((u * 13.5, -13.0, 0.4), (3.8, 3.8, 5.4), s_ * 1.1, taper=0.85, pattern=4)
        b.lathe((u * 13.5, -13.0, 5.8), [(0.9, 0), (2.3, 1.2), (2.4, 1.8), (0, 1.5)], IRON * 4, 10, metal=0.8, rough=0.4)
        fire(b, (u * 13.5, -13.0, 7.2), 1.9, 5)
    for x, y, zz, h in ((-8, -1, 52, 5), (6, 1, 48.6, 4), (-24, 2, 34, 5), (24, 2, 25, 4.5), (-20, -11, 0.5, 5), (22, -12, 0.5, 4), (15.5, 0, 28.6, 4)):
        tuft(b, x, y, h, 11, GREEN * 1.8, zz if zz < 40 else 39.0)
    man(b, 5.4, -11.6, 1.6, math.pi - 0.4, MUSTARD, arms=(0.4, 1.4), big=1.05)
    for x, y, s in ((-28, -8, 2.8), (29, -8, 2.4), (-17, -14, 1.5), (19.5, -15, 1.3)):
        rock(b, x, y, s, 1.5)


def rock_arch(b):
    """A bow of rock that wind and lava left, one sees the sky through it; people climb"""
    ground(b, 46, 17, 0.6, 0.45)
    t, n = np.linspace(0, 1, 30), 14
    way = np.stack([-29 + 60 * t + 3 * np.sin(5 * t), 3 + 2.0 * np.sin(4 * t), -3 + 46 * np.sin(math.pi * np.clip(t, 0.0, 1.0)).clip(0) ** 0.62], 1)
    a = np.linspace(0, TAU, n + 1)
    T, A = np.meshgrid(t, a, indexing="ij")
    rad = (5.6 + 7.5 * np.abs(2 * T - 1) ** 3.0) * (0.70 + 0.60 * P.ridged(np.cos(A) * 1.2 + 4, np.sin(A) * 1.2 + T * 6, 6, 3))
    tube(b, way, rad, np.repeat(code(0.25 + 0.4 * P.cloud(t * 5, t * 0, 4, 3), 90 + 0 * t), n + 1, 0), n, False, pattern=30, id=0, rough=0.85, shade=0.9)
    crag(b, -33, 3, 13, 10.5, 24, 0.55, 18, 9, 0.5)
    crag(b, 35, 4, 10, 9.5, 17, 0.6, 16, 8, 0.2)
    crag(b, -41, -4, 5, 5, 9.5, 0.6, 11, 6, 0.1)
    for s in (0, 1):                                                               # a ladder of ropes, someone is on it
        rope(b, (4 + 3 * s, 0.6, 39.5), (4 + 3 * s, -2.4, 0.4), 0, 0.17, 2)
    for i in range(15):
        f = i / 15
        b.bar((3.8, 0.5 - 2.9 * f, 38 - 37 * f), (7.2, 0.5 - 2.9 * f, 38 - 37 * f), 0.24, WOOD * 1.9, 4, pattern=3)
    man(b, 5.5, -2.4, 17.0, math.pi, RUST * 1.7, arms=(1.8, 1.4), big=1.1)
    man(b, 9.6, -5.4, 0.5, 2.2, TEAL * 1.6, arms=(0.4, 1.7), big=1.1)
    for x, f in ((-11.5, 0.30), (20.0, 0.83)):                                         # lamps on chains
        k = int(np.argmin(np.abs(way[:, 0] - x)))
        z = way[k, 2] - 4.0
        b.bar((x, 0, z), (x, 0, z - 9), 0.13, IRON * 3, 4)
        lantern(b, x, 0, z - 14, 1.5)
    for i in range(9):
        b.box((-14 + 3.6 * i, -9 + 2.0 * math.sin(i * 0.7), 0.35), (3.0, 4.6, 0.7), STONE * b.rng.uniform(0.9, 1.5), b.rng.uniform(-0.2, 0.2), pattern=22)
    with b.put(-13.5, -4, 0.4, 0.2):
        crate(b, 0, 0, 0, 4.0)
        barrel(b, 4.4, 0.6, 0, 1.7, 4.8, TEAL * 1.3)
    for x, y, z, h in ((-12, 2, 44.0, 0.1), (24, -10, 0.4, 5), (-27, -10, 0.4, 5), (35, -9, 0.4, 4.4)):
        tuft(b, x, y, h, 11, GREEN * 1.6, z if z < 10 else 0.4)
    k = way[14]
    log(b, k + (0, 0, 3), k + (0, 0, 12.0), 0.25, WOOD * 1.2, 5)
    cloth(b, k + (0, 0, 11.8), (1, -0.2, 0), 8, 3.0, (TEAL * 1.6, CREAM, TEAL * 1.6), 0.6, 6)


def balloon(b):
    """Explorers get ready to look at the crater from above"""
    sandy(b, 33, 16.5, 0.6, 0.95)
    c, n = np.array((2.0, 3.0, 0.0)), 24
    q = [(2.6, 19.5), (4.6, 22.5), (9.0, 28.0), (13.2, 34.5), (15.2, 41.5), (14.4, 48.5), (10.8, 54.5), (5.6, 58.3), (0.0, 59.6)]
    for i in range(n):
        a0, a1 = i * TAU / n, (i + 1) * TAU / n
        X = np.array([[(c[0] + r * (1.035 if e == 1 else 1) * math.cos(a), c[1] + r * (1.035 if e == 1 else 1) * math.sin(a), z) for e, a in enumerate((a0, (a0 + a1) / 2, a1))] for r, z in q])
        kind = i // 2 % 3
        col = np.array([[(CREAM, RUST * 2.0, TEAL * 1.8)[kind] if not 4 <= j <= 4 else (MUSTARD if kind != 0 else RUST * 1.6)] * 3 for j in range(len(q))])
        sheet(b, X, col, rough=0.55, coat=0.15, shade=(0.62 + 0.38 * np.clip((X[..., 2] - 19) / 30, 0, 1)).ravel())
    b.lathe((c[0], c[1], 19.0), [(2.7, 0), (2.7, 0.8)], WOOD, 14)
    base = 8.6
    fire(b, (c[0], c[1], base + 7.0), 1.5, 5)
    b.lathe((c[0], c[1], base + 5.9), [(0.9, 0), (0.8, 1.2), (0, 1.2)], IRON * 4, 8, metal=0.9, rough=0.4)
    for u in (-1, 1):
        for v in (-1, 1):
            p = c + (u * 2.7, v * 2.2, base + 4.0)
            b.bar(p, c + (u * 1.9, v * 1.9, 19.4), 0.14, ROPE, 4)
            b.bar(p, c + (u * 0.6, v * 0.5, base + 6.4), 0.13, IRON * 3, 4)
    for i in range(4):                                                              # the basket is woven
        b.box(c + (0, 0, base + 1.05 * i), (5.6 + 0.12 * (i % 2), 4.6 + 0.12 * (i % 2), 1.0), np.array((0.46, 0.28, 0.12)) * (1.1 if i % 2 else 0.8), pattern=3, bottom=True, top=(0.05, 0.03, 0.02))
    b.box(c + (0, 0, base + 4.1), (6.1, 5.1, 0.5), RUST * 1.3, top=(0.06, 0.03, 0.02), bottom=True)
    man(b, c[0] - 1.2, c[1] - 0.4, base + 1.2, 0.2, TEAL * 1.7, arms=(0.3, 1.8))
    man(b, c[0] + 1.3, c[1] - 0.2, base + 1.2, -0.3, MUSTARD, hat="helm", arms=(0.4, 0.4))
    for x, y in ((-20, -9), (24, -8.5), (-17, 12), (21, 12)):                          # ropes that hold it
        e = c + (3 * np.sign(x), 2.4 * np.sign(y), base + 0.4)
        rope(b, e, (x, y, 1.4), 0.8, 0.16, 5)
        log(b, (x, y, 0), (x + 0.5 * np.sign(x), y, 2.6), 0.4, WOOD * 1.6, 5)
    for x, y in ((-3.4, -2.6), (7.2, -2.6)):
        b.box((x, y, base - 0.2), (1.4, 1.4, 1.9), SAND * 1.1, taper=0.8, pattern=3)
    man(b, -18.0, -8.4, 0.5, -1.3 + math.pi, RUST * 1.7, arms=(1.2, 1.2), big=1.15)
    man(b, 13, -9.5, 0.5, 2.4, CREAM * 0.8, arms=(0.4, 1.7), big=1.15)
    for i in range(4):                                                              # a stair up to it
        b.box((-4.5 + 1.5 * i, -4.6, 0.5), (1.6, 4.0, 1.9 * (i + 1)), WOOD * (1.7 if i % 2 else 1.4), pattern=33, id=3)
    b.box((2.6, -3.9, 0.5), (5.4, 5.0, 7.6), WOOD * 1.2, pattern=33, id=3)
    crate(b, 19, -2.6, 0.5, 5.0, 0.2)
    crate(b, 24.5, -1.8, 0.5, 4.0, -0.3, 1.3)
    crate(b, 19.3, -2.4, 5.5, 3.2, 0.7, 1.2)
    barrel(b, 27.6, -7.0, 0.5, 1.8, 5.0, TEAL * 1.4)
    hut(b, -23.5, 5, 0.4, 9.5, 8.0, 8.5, 0.15, CREAM * 0.75, tuple(RUST * 1.5), 1.0, 0.12, (), 0.7)
    for x, y, h in ((-30, -3, 4.5), (30, 3, 5), (4, -13.5, 3.4)):
        tuft(b, x, y, h, 11)


def wind_mill(b):
    """A white mill on a round wall of stones, a store beside it, sacks and a cart"""
    ground(b, 37, 17, 0.6, 0.4)
    white = np.array((0.80, 0.72, 0.56))
    x, y = -8.0, 4.0
    b.lathe((x, y, 0), [(13.6, 0), (12.8, 7.0), (0, 7.0)], STONE * 1.5, 20, smooth=False, pattern=4, rough=0.9)
    b.lathe((x, y, 6.6), [(13.6, 0), (13.6, 1.0), (0, 1.0)], WOOD * 1.9, 20, smooth=False, pattern=3)
    for i in range(15):                                                           # a gallery with a rail goes around it
        a, c = (math.pi + (i + q) * math.pi / 15 for q in (0, 1))
        p, q = (np.array((x + 13.1 * math.cos(w), y + 13.1 * math.sin(w), 7.6)) for w in (a, c))
        b.bar(p, p + (0, 0, 3.0), 0.24, WOOD * 1.8, 4)
        b.bar(p + (0, 0, 3.0), q + (0, 0, 3.0), 0.26, RUST * 1.9, 4)
    b.lathe((x, y, 7.4), [(10.0, 0), (9.1, 7), (8.1, 16), (7.2, 25), (6.9, 29)], white, 18, pattern=4, rough=0.85)
    for z, q in ((7.6, 10.2), (35.4, 7.5)):
        b.lathe((x, y, z), [(q, 0), (q, 1.3), (q - 0.8, 1.3)], RUST * 1.7, 18, smooth=False, rough=0.7)
    b.lathe((x, y, 36.6), [(8.3, 0), (7.6, 2.4), (5.2, 5.4), (2.0, 7.4), (0, 8.0)], RUST * 1.8, 14, smooth=False, pattern=3, rough=0.7)
    b.ball((x, y, 45.0), 0.9, MUSTARD, 8, metal=0.5, rough=0.4)
    front = lambda z: y - (10.0 - 0.107 * (z - 7.4))
    b.box((x, front(7.6) + 0.2, 7.6), (4.6, 1.2, 7.4), WOOD * 0.8, pattern=3)
    b.box((x, front(7.6) - 0.3, 7.6), (3.4, 0.8, 6.6), TEAL * 1.3, pattern=33, id=3)
    for dx, z in ((0, 19.5), (-3.6, 27.0), (3.9, 25.0)):
        f = y - math.sqrt(max((y - front(z)) ** 2 - dx * dx, 0))
        b.box((x + dx, f + 0.3, z), (3.2, 1.2, 3.8), WOOD * 0.8, pattern=3)
        b.box((x + dx, f - 0.2, z + 0.5), (2.2, 0.6, 2.8), (2.6, 1.45, 0.45), pattern=255)
    hub = np.array((x, y - 9.8, 38.6))                                            # the sails
    b.bar(hub + (0, 4.5, 0), hub - (0, 0.8, 0), 0.95, WOOD * 1.3, 8, pattern=3)
    b.ball(hub - (0, 0.8, 0), 1.3, MUSTARD, 8, rough=0.5)
    for i in range(4):
        a = i * TAU / 4 + 0.42
        c, d = np.array((math.cos(a), 0, math.sin(a))), np.array((-math.sin(a), 0, math.cos(a)))
        log(b, hub, hub + c * 21.0, 0.48, WOOD * 1.6, 6, 0.3)
        for k in range(5):
            u, v, g = 5.0 + 3.1 * k, 7.9 + 3.1 * k, (0, 0.8, 0)
            b.quad([hub + c * u + d * 0.4, hub + c * v + d * 0.4, hub + c * v + d * 4.6 + g, hub + c * u + d * 4.6 + g], CREAM * 1.1 if k % 2 else RUST * 2.1, rough=0.85, shade=1.0)
            b.quad([hub + c * u + d * 4.6 + g, hub + c * v + d * 4.6 + g, hub + c * v + d * 0.4, hub + c * u + d * 0.4], CREAM * 0.8, rough=0.85, shade=1.0)
            b.bar(hub + c * v + d * 0.2, hub + c * v + d * 4.7 + g, 0.17, WOOD * 1.4, 4)
        b.bar(hub + c * 5 + d * 4.6 + (0, 0.8, 0), hub + c * 20.5 + d * 4.6 + (0, 0.8, 0), 0.2, WOOD * 1.4, 4)
    for i in range(7):                                                            # stairs to the gallery
        b.box((x + 15.0 + 1.5 * (6 - i), -8.0 + 0.6 * i, 0), (1.7, 4.2, 1.1 * (i + 1)), STONE * b.rng.uniform(1.3, 1.8), pattern=4)
    hut(b, 23.5, 6.5, 0.4, 16, 11, 10.5, -0.10, white * 0.95, tuple(MUSTARD * 0.85), 1.0, -0.2, (0.22,), 0.72)
    for u, v, z in ((-28, -6, 0.4), (-25.2, -6.6, 0.4), (-26.6, -5.6, 3.0), (-30.2, -4.6, 0.4)):      # sacks of flour
        b.ball((u, v, z + 1.35), 1.6, CREAM * 0.9, 8, squash=0.95, bumps=0.12, pattern=3)
    man(b, -20.6, -9.0, 0.5, 0.7, TEAL * 1.6, arms=(0.9, 0.6), big=1.1)
    man(b, x + 7.5, y - 10.0, 7.6, 0.2, MUSTARD, arms=(0.3, 1.6), big=1.1)
    for u, v, h in ((-34, 2, 5), (32, -5, 4.5), (-14, -12.5, 3.6), (10, -11.5, 3.4)):
        tuft(b, u, v, h, 11, GREEN * 1.9)


def star_house(b):
    """The house of the star watchers: warm yellow stone, a dome of copper with a slit, a big telescope looks out"""
    ground(b, 42, 17.5, 0.6, 0.3)
    warm, trim = np.array((0.66, 0.40, 0.15)), np.array((0.82, 0.70, 0.48))
    b.box((0, 4, 0), (68, 23, 3.0), STONE * 1.6, pattern=4)
    b.box((0, 4, 3.0), (69, 24, 0.8), trim * 0.9, pattern=4, bottom=True)
    for i in range(4):
        b.box((0, -9.4 - 1.5 * (3 - i) / 2, 0), (13, 1.5 * (4 - i), 0.95 * (i + 1)), trim * (0.8 + 0.06 * i), pattern=4)
    for s in (-1, 1):                                                             # two wings with round windows and small domes
        h = 17.0 if s < 0 else 12.5
        b.box((s * 23, 5, 3.8), (19, 16, h), warm * (1.0 if s < 0 else 1.1), pattern=4)
        b.box((s * 23, 5, 3.8 + h), (21, 18, 1.4), trim, pattern=4, bottom=True)
        for k in (-1, 0, 1):
            u = s * 23 + 5.6 * k
            q = lambda e, z: [(u - e, z), (u + e, z), (u + e, z + 4.2), (u + e * 0.7, z + 5.4), (u, z + 6.0), (u - e * 0.7, z + 5.4), (u - e, z + 4.2)]
            cut(b, q(1.75, 6.6), -3.5, -2.8, trim, pattern=4)
            cut(b, q(1.15, 7.0), -3.7, -3.3, (2.6, 1.45, 0.45), pattern=255)
        b.lathe((s * 23, 5, 5.2 + h), [(6.0, 0), (6.0, 1.4), (5.2, 3.8), (3.0, 5.8), (0, 6.6)], TEAL * 1.5, 14, pattern=3, rough=0.5)
        b.cone((s * 23, 5, 11.6 + h), 0.5, 3.0, MUSTARD, 6, metal=0.5, rough=0.4)
    b.lathe((0, 5, 3.8), [(12.0, 0), (11.4, 28.0)], warm * 1.12, 22, pattern=4, rough=0.85)
    for z, q in ((3.8, 12.7), (18.5, 12.3), (31.2, 12.9)):
        b.lathe((0, 5, z), [(q, 0), (q, 1.4), (q - 1.2, 1.4)], trim, 22, smooth=False, pattern=4)
    for a in (-0.72, 0.0, 0.72):                                                  # tall windows around the tower
        with b.put(0, 5, 0, a):
            for z, h in ((21.5, 6.6),) if a == 0 else ((21.5, 6.6), (8.5, 6.6)):
                q = lambda e, g: [(-e, z - g), (e, z - g), (e, z + h - 1.6), (0, z + h + g), (-e, z + h - 1.6)]
                cut(b, q(2.0, 0.6), -12.4, -11.0, trim, pattern=4)
                cut(b, q(1.3, 0.0), -12.6, -12.0, (2.6, 1.45, 0.45), pattern=255)
    b.box((0, -7.2, 3.8), (6.4, 1.6, 9.4), trim * 1.05, pattern=4)
    b.box((0, -8.1, 3.8), (4.6, 0.6, 7.8), TEAL * 1.2, pattern=33, id=3)
    n, m = 22, 8                                                                  # the dome: ribs of copper, dark where it is open
    for i in range(n):
        a0, a1 = -math.pi / 2 + (i + 0.5) * TAU / n, -math.pi / 2 + (i + 1.5) * TAU / n
        if i == n - 1:
            continue
        c = np.array((0.74, 0.30, 0.10)) * (1.0 if i % 2 else 0.80)
        X = np.array([[(12.0 * math.cos(e) * math.cos(a), 5 + 12.0 * math.cos(e) * math.sin(a), 32.6 + 13.5 * math.sin(e)) for a in (a0, a1)] for e in np.linspace(0, math.pi / 2 * 0.985, m)])
        mid = (a0 + a1) / 2
        sheet(b, X, c, (math.cos(mid), math.sin(mid), 0.6), rough=0.42, metal=0.25, shade=1.1)
    b.lathe((0, 5, 32.6), [(11.0, 0), (9.4, 6.4), (5.0, 11.0), (0, 12.4)], (0.03, 0.022, 0.018), 14, rough=0.9)
    b.ball((0, 5, 46.4), 1.1, MUSTARD, 8, metal=0.5, rough=0.4)
    p, d = np.array((0, -1.0, 38.0)), np.array((0, -0.80, 0.60))                    # the telescope
    tube(b, [p - d * 2, p + d * 5.5, p + d * 5.6, p + d * 10.5], [1.35, 1.35, 1.75, 1.75], CREAM * 1.05, 10, True, rough=0.4, coat=0.5)
    for q in (0.5, 5.2, 9.9):
        tube(b, [p + d * q, p + d * (q + 0.7)], 1.95 if q > 5 else 1.55, MUSTARD, 10, True, rough=0.4, metal=0.4)
    man(b, 6.6, -9.6, 0.6, 0.6, TEAL * 1.7, arms=(0.3, 1.5), big=1.1)
    man(b, -11.5, -5.5, 3.8, -0.4, RUST * 1.8, arms=(0.9, 0.4), big=1.1)
    for s in (-1, 1):
        lamp_post(b, s * 15, -11.0, 11, -s, 1.0)
        b.ball((s * 35.5, -7.5, 2.2), 3.0, GREEN * 1.5, 10, squash=0.85, bumps=0.22, pattern=21, rough=0.9)
    for u, v, h in ((-26, -11.5, 4), (27, -11.0, 4.4)):
        tuft(b, u, v, h, 10, GREEN * 1.9)


ROW0 = [glow_stones, boulders, lantern_stake, tools, supplies, dry_grass, warning_post, egg_nest, cairn, ore_bucket, horned_skull, helmet, lizard, camp_fire, fern]
VIEWS = [(172, 26, 20)]                                              # the volcano stands there: only low things before it
ROW1 = [ore_train, old_bones, camp, crystal_rock, drill_machine, burnt_trees, rope_way, small_vent, weather_station, standing_stones, supply_wagon, fire_bowls, water_tank, green_islet, dig_site]
ROW2 = [fire_temple, hot_springs, star_house, fortress, balloon, lava_cliff, winding_tower, mine_mouth, foundry, terrace_fields, watch_tower, miners_village, stone_garden, rock_arch, basalt_steps, stone_guardian, lava_brook, wind_mill]      # this order puts something tall and light into most pictures of the large boards (work/order.py)
WARM = (0.50, 0.24, 0.07)
LAMPS = dict(glow_stones=[(0, 0, 8, GLOW)], camp_fire=[(0, 0, 9, WARM)], lantern_stake=[(1.5, 0, 7, WARM)], camp=[(1, -3, 14, WARM)], small_vent=[(0, -3, 20, GLOW)], fire_bowls=[(-6.8, 0, 14, WARM), (6.8, 0, 14, WARM)],
             burnt_trees=[(0, 0, 15, (0.25, 0.07, 0.015))], rope_way=[(0, 0, 12, GLOW)], standing_stones=[(3, -3.4, 11, WARM)], fire_temple=[(0, -18, 22, WARM)], fortress=[(0, -8, 20, WARM)], mine_mouth=[(0, -10, 18, WARM)],
             stone_guardian=[(0, -13, 24, WARM)], lava_cliff=[(0, -9, 32, (0.95, 0.27, 0.05))], lava_brook=[(-4, -14, 20, GLOW)], foundry=[(0, -9, 20, (0.8, 0.27, 0.06))], miners_village=[(-14, -9, 13, WARM)], watch_tower=[(-10, -5, 14, (0.25, 0.12, 0.04))],
             basalt_steps=[(4.5, -10, 24, GLOW)], star_house=[(0, -12, 18, WARM)])

SEED = dict(fire_temple=207, hot_springs=208, balloon=209, mine_mouth=210, stone_garden=211, fortress=212, lava_brook=213, winding_tower=214, miners_village=215, stone_guardian=216, terrace_fields=217, lava_cliff=218, watch_tower=219, basalt_steps=220, foundry=221, rock_arch=222, wind_mill=223, star_house=224)      # stays with a piece when the order changes


def pieces(night=False):
    out = []
    for ring, row in enumerate((ROW0, ROW1, ROW2)):
        for k, make in enumerate(row):
            b = B(SEED.get(make.__name__, 100 * ring + k + 7))
            make(b)
            out.append(dict(name=make.__name__, ring=ring, b=b, lamps=LAMPS.get(make.__name__, [])))
    return out
