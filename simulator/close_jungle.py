"""What stands close around the board in the jungle: small finds at the edge, then camp things and carved stones, then ruins, tree houses, ponds and huts.

Every piece looks to -y (that side is turned to the paper). Numbers in cm. The shapes, patterns and colours come from place_jungle.py."""
import math
from contextlib import contextmanager

import numpy as np

import place_jungle as P
from place_jungle import DARK, FEATHERS, GREENS, OCHRE, PALE, RED, ROPE, STONE, TAU, TEAL, WOOD

THATCH, STRAW, CLAY, CANVAS = (0.50, 0.33, 0.12), (0.66, 0.48, 0.20), (0.50, 0.20, 0.09), (0.74, 0.66, 0.48)
BARK, BOARD, IRON, GOLD = (0.24, 0.17, 0.10), (0.40, 0.25, 0.12), (0.10, 0.10, 0.10), (0.95, 0.62, 0.13)
MOSSY, EARTH, LAWN, BAMBOO = (0.14, 0.24, 0.035), (0.30, 0.21, 0.11), (0.13, 0.30, 0.03), (0.42, 0.46, 0.09)
SKIN = [(0.42, 0.23, 0.13), (0.62, 0.38, 0.24), (0.25, 0.13, 0.07)]
FRONT = -math.pi / 2                                                # the direction of place_jungle's shapes that look to the paper


def rot(x=0.0, y=0.0, z=0.0):
    (a, b), (c, d), (e, f) = ((math.cos(q), math.sin(q)) for q in (x, y, z))
    return np.array([[e, -f, 0], [f, e, 0], [0, 0, 1]]) @ np.array([[c, 0, d], [0, 1, 0], [-d, 0, c]]) @ np.array([[1, 0, 0], [0, a, -b], [0, b, a]])


class Close(P.Jungle):
    def __init__(self, seed):
        super().__init__(120, tuple(1.35 * q for q in (0.36, 0.46, 0.50)), (0.13, 0.16, 0.07), seed)

    @contextmanager
    def put(self, at=(0, 0, 0), turn=0.0, big=1.0, x=0.0, y=0.0):
        """What is built inside is made around 0, 0, 0 and then tilted (x, y), turned, made larger and moved"""
        first = len(self.v)
        yield self
        R, k = rot(x, y, turn), 32767 / self.extent
        for a in self.v[first:]:
            p = a["pos"][:, :3].astype(float) @ R.T * big + np.asarray(at, float) * k
            a["pos"][:, :3] = np.round(np.clip(p, -32767, 32767))
            a["normal"][:, :3] = np.round(a["normal"][:, :3].astype(float) @ R.T)

    # ---- shapes
    def tube(self, way, r, color, n=6, **k):
        """A bent round thing along a way of places; r = one radius for every place"""
        W = np.asarray(way, float)
        r = np.broadcast_to(r, len(W)).astype(float)
        T = np.gradient(W, axis=0)
        T /= np.linalg.norm(T, axis=1)[:, None] + 1e-9
        u = np.cross(T[0], (0, 0, 1.0) if abs(T[0][2]) < 0.8 else (1.0, 0, 0))
        a, V, N = np.linspace(0, TAU, n + 1), [], []
        for p, t, q in zip(W, T, r):
            u = u - t * (u @ t)
            u /= np.linalg.norm(u) + 1e-9
            m = np.outer(np.cos(a), u) + np.outer(np.sin(a), np.cross(t, u))
            V.append(p + m * q)
            N.append(m)
        g = np.arange((len(W) - 1) * (n + 1)).reshape(-1, n + 1)[:, :-1].ravel()
        c = np.asarray(color, float)
        self.add(np.vstack(V), np.vstack(N), np.concatenate([np.stack([g, g + 1, g + n + 2], 1), np.stack([g, g + n + 2, g + n + 1], 1)]), np.repeat(c, n + 1, 0) if c.ndim > 1 else c, **k)

    def wood(self, a, b, r, color=BARK, n=5):
        self.bar(a, b, r, np.asarray(color) * self.rng.uniform(0.85, 1.2), n, pattern=3, rough=0.9)

    def rope(self, a, b, sag=0.0, r=0.12, color=ROPE, k=6):
        t = np.linspace(0, 1, k + 1)[:, None]
        self.tube(np.asarray(a, float) * (1 - t) + np.asarray(b, float) * t - (0, 0, 4 * sag) * t * (1 - t), r, color, 3, rough=0.9)

    def patch(self, rx, ry, color=MOSSY, z=0.5, at=(0, 0), wild=0.10, n=26, kind=5, up=None):
        """A thin piece of ground with an uneven edge that runs out into the floor"""
        a, g = np.linspace(0, TAU, n + 1), self.rng
        e = 1 + wild * (np.sin(3 * a + g.uniform(0, 6)) + 0.7 * np.sin(5 * a + g.uniform(0, 6)) + 0.4 * np.sin(8 * a + g.uniform(0, 6))) / 1.6
        e = e * (1 - wild)
        q, h = np.array((0.0, 0.45, 0.80, 0.93, 1.0)), z * np.array((1.0, 1.0, 0.9, 0.55, -0.1)) if up is None else np.asarray(up, float)
        V = np.stack([at[0] + np.outer(q, rx * e * np.cos(a)), at[1] + np.outer(q, ry * e * np.sin(a)), np.repeat(h[:, None], n + 1, 1)], 2)
        self.surface(V, np.asarray(color) * (0.62 if kind == 33 else 1.0), rough=0.95, pattern=39 if kind == 5 else kind, id=5 if kind == 5 else 0, shade=np.full(V.shape[:2], 0.92))

    def tufts(self, count, rx, ry, h=2.6, at=(0, 0), ring=0.0, color=LAWN, z=0.2):
        """Grass: ring = 0 everywhere in the oval, 0.9 only along its edge"""
        g = self.rng
        a, d = g.uniform(0, TAU, count), np.sqrt(g.uniform(ring ** 2, 1, count))
        Q = np.stack([at[0] + rx * d * np.cos(a), at[1] + ry * d * np.sin(a), np.full(count, z)], 1)
        for _ in range(3):
            e = g.uniform(0, TAU, count)
            D = np.stack([0.5 * np.cos(e), 0.5 * np.sin(e), np.ones(count)], 1)
            self.leaves(Q + g.normal(size=Q.shape) * (0.35, 0.35, 0), D, np.stack([-np.cos(e), -np.sin(e), 1.3 + 0 * e], 1), h * g.uniform(0.6, 1.3, count), h * 0.17, np.asarray(color) * g.uniform(0.6, 1.5, (count, 1)), 0.9, 0.15, True)

    def ivy(self, top, long, color=None, out=(0, -1), size=1.5):
        """A thin plant that hangs down"""
        g, top = self.rng, np.asarray(top, float)
        color = np.asarray(GREENS[g.integers(5)] if color is None else color)
        long = min(long, top[2] - 0.3)
        k = max(int(long / 1.6), 3)
        t = np.linspace(0, 1, k + 1)
        Q = top + np.stack([0.05 * long * np.sin(t * 5 + top[0]), 0 * t, -t * long], 1)
        self.tube(Q[::2] if k > 5 else Q, 0.10, color * 0.6, 3, rough=0.9)
        n = np.tile((*out, 0.4), (k + 1, 1)) + g.normal(size=(k + 1, 3)) * 0.4
        self.leaves(Q, np.stack([np.where(np.arange(k + 1) % 2, 1, -1) * 0.8, out[1] * 0.3 + 0 * t, -0.8 + 0 * t], 1), n, size * g.uniform(0.8, 1.3, k + 1), size * 0.6, color * g.uniform(0.8, 1.6, (k + 1, 1)), 0.95)

    def bush(self, at, r, color=None, count=26):
        self.clump((at[0], at[1], (at[2] if len(at) > 2 else 0) + r * 0.45), r, np.asarray(GREENS[(0, 1, 3)[self.rng.integers(3)]] if color is None else color) * 1.25, count, r * 0.62)

    def flower(self, at, h, r, color, petals=6, lean=0.45):
        x, y, z = at
        a = np.arange(petals) * TAU / petals + self.rng.uniform(0, 1)
        self.bar(at, (x, y, z + h), 0.08 + r * 0.03, GREENS[3], 3)
        D = np.stack([np.cos(a), np.sin(a), np.full(petals, lean)], 1)
        self.leaves(np.tile((x, y, z + h), (petals, 1)), D, -D * 0.4 + (0, 0, 1), r, r * 0.75, color, 1.0, 0.12)
        self.ball((x, y, z + h + r * 0.12), r * 0.26, (0.95, 0.66, 0.08), 4)

    def tree(self, at, h, r, color, clumps=6, lean=(0, 0), flat=0.55, leaves=26):
        """A small jungle tree: a bent trunk, branches, an umbrella of leaves not wider than r"""
        g, x, y = self.rng, at[0], at[1]
        t = np.linspace(0, 1, 6)
        z = at[2] if len(at) > 2 else 0
        M = np.stack([x + lean[0] * t ** 2, y + lean[1] * t ** 2, z + h * 0.86 * t], 1)
        self.tube(M, h * (0.034 - 0.018 * t) + h * 0.03 * np.exp(-t * 16), BARK, 7, pattern=39, id=4, rough=0.9)
        for i in range(clumps):
            a, q = i * 2.39996 + x, math.sqrt((i + 0.3) / clumps)
            s = r * g.uniform(0.40, 0.52)
            c = (M[-1][0] + (r - s) * q * math.cos(a), M[-1][1] + (r - s) * q * math.sin(a), z + h * (0.96 - 0.16 * q * q) - s * 0.3)
            self.tube([M[3], (M[4] + c) / 2 - (0, 0, h * 0.02), c], (h * 0.014, h * 0.010, h * 0.006), BARK, 4, pattern=39, id=4, rough=0.9)
            self.clump(c, s, np.asarray(color) * g.uniform(0.85, 1.3), leaves, s * 0.45, flat)

    def small_palm(self, at, h, r, color=GREENS[1], lean=(0, 0), count=9, fruit=False):
        g, t = self.rng, np.linspace(0, 1, 6)
        M = np.stack([at[0] + lean[0] * t ** 2, at[1] + lean[1] * t ** 2, at[2] + h * 0.80 * t], 1)
        self.tube(M, h * (0.028 - 0.010 * t) + h * 0.02 * np.exp(-t * 14), (0.34, 0.24, 0.14), 7, pattern=33, id=4, rough=0.9)
        for i in range(count):
            self.frond(M[-1], i * TAU / count + g.uniform(-0.15, 0.15), r * g.uniform(1.0, 1.18), g.uniform(0.35, 0.95), g.uniform(0.95, 1.45), r * 0.32, np.asarray(color) * g.uniform(0.8, 1.35), 9)
        if fruit:
            for a in (0.3, 2.2, 4.1, 5.2):
                self.ball(M[-1] + (h * 0.035 * math.cos(a), h * 0.035 * math.sin(a), -h * 0.03), h * 0.028, (0.36, 0.20, 0.06), 6)

    # ---- things people made
    def thatch(self, at, r, h, color=THATCH, n=12, rows=3, squash=1.0):
        """A round roof of dry leaves in rows, with a rough edge"""
        for i in range(rows):
            lo, hi = i / rows, min((i + 1.35) / rows, 1.0)
            c = np.asarray(color) * (0.80 + 0.22 * i)
            self.lathe((at[0], at[1], at[2] + h * lo), [(r * (1 - lo) ** 0.85 + 0.35, 0), (max(r * (1 - hi) ** 0.85, 0.0), h * (hi - lo))], c, n, squash=squash, pattern=33, id=1, rough=0.95)
            m = int(n * 2.4 * (1 - lo * 0.6))
            a = np.linspace(0, TAU, m, endpoint=False)
            q = r * (1 - lo) ** 0.85 + 0.2
            D = np.stack([np.cos(a), np.sin(a) * squash, -1.5 + self.rng.uniform(-0.4, 0.4, m)], 1)
            self.leaves(np.stack([at[0] + q * 0.95 * np.cos(a), at[1] + q * 0.95 * np.sin(a) * squash, np.full(m, at[2] + h * lo + 0.35)], 1), D, np.stack([np.cos(a), np.sin(a), 0.6 + 0 * a], 1), r * 0.16 + 0.8, 5.5 * r / m, c * self.rng.uniform(0.7, 1.35, (m, 1)), 0.9, 0.0, True)
        self.lathe((at[0], at[1], at[2] + h * 0.94), [(0.7, 0), (0.45, 1.0), (0.8, 1.5), (0, 2.6)], ROPE, 6, pattern=3)

    def gable(self, at, wide, deep, h, color=THATCH, over=1.5):
        """A roof with two sides, the ridge from left to right; at = middle of its lower edge"""
        x, y, z = at
        w, d = wide / 2 + over, deep / 2 + over
        for s in (-1, 1):
            for i in range(3):
                a, b = i / 3, min((i + 1.25) / 3, 1)
                c = np.asarray(color) * (0.82 + 0.18 * i)
                lift = 0.35 * (3 - i) / 3
                self.quad([(x - w, y + s * d * (1 - a), z + h * a + lift), (x + w, y + s * d * (1 - a), z + h * a + lift), (x + w * 0.94, y + s * d * (1 - b), z + h * b + lift * 0.6), (x - w * 0.94, y + s * d * (1 - b), z + h * b + lift * 0.6)], c, pattern=33, id=1, rough=0.95)
                m = int(wide * 1.1)
                X = np.linspace(x - w, x + w, m)
                self.leaves(np.stack([X, np.full(m, y + s * d * (1 - a) * 0.985), np.full(m, z + h * a + lift + 0.15)], 1), np.stack([0 * X + self.rng.normal(size=m) * 0.12, np.full(m, s * 0.8), np.full(m, -1.2)], 1), np.tile((0, s, 0.7), (m, 1)), 1.7, 2.6 * w / m, c * self.rng.uniform(0.7, 1.3, (m, 1)), 0.9, 0, True)
        for s in (-1, 1):
            self.add([(x + s * w * 0.90, y - d, z), (x + s * w * 0.90, y + d, z), (x + s * w * 0.90, y, z + h)], np.tile((s, 0, 0), (3, 1)), [(0, 1, 2)], np.asarray(BOARD) * 0.6, pattern=3)
        self.bar((x - w, y, z + h + 0.2), (x + w, y, z + h + 0.2), 0.45, ROPE, 5, pattern=3)

    def ladder(self, a, b, wide=2.2, step=1.7, r=0.16, color=ROPE):
        a, b = np.asarray(a, float), np.asarray(b, float)
        s = np.cross(b - a, (0, 1.0, 0.02))
        s = s / np.linalg.norm(s) * wide / 2
        for k in (-1, 1):
            self.bar(a + s * k, b + s * k, r, color, 4, pattern=3)
        m = max(int(np.linalg.norm(b - a) / step), 2)
        for i in range(m):
            p = a + (b - a) * (i + 0.6) / m
            self.bar(p - s * 1.1, p + s * 1.1, r * 1.1, BOARD, 4, pattern=3)

    def lamp(self, at, r=0.7):
        """A lantern: iron, a warm glass"""
        x, y, z = at
        self.cylinder((x, y, z), r, r * 0.3, IRON, 6, rough=0.5)
        self.cylinder((x, y, z + r * 0.3), r * 0.7, r * 1.7, (1.9, 1.05, 0.32), 6, pattern=255)
        self.cone((x, y, z + r * 2.0), r * 1.2, r * 0.9, IRON, 6, rough=0.5)

    def fire(self, at, r=1.6):
        x, y, z = at
        for i in range(7):
            a = i * TAU / 7
            self.rock((x + r * 1.5 * math.cos(a), y + r * 1.5 * math.sin(a), z + r * 0.15), r * 0.42, n=5)
        for i in range(4):
            a = i * TAU / 4 + 0.4
            self.wood((x + r * math.cos(a), y + r * math.sin(a), z + 0.2), (x - 0.2 * r * math.cos(a), y - 0.2 * r * math.sin(a), z + r * 0.9), r * 0.16, (0.09, 0.05, 0.03))
        for i, (d, h, c) in enumerate(((0.0, 2.3, (2.4, 0.72, 0.06)), (0.38, 1.5, (2.2, 0.42, 0.03)), (0.36, 1.7, (2.6, 1.15, 0.16)), (0.40, 1.2, (2.2, 0.50, 0.04)))):
            a = i * 2.3
            self.lathe((x + d * r * math.cos(a), y + d * r * math.sin(a), z + 0.2), [(0.18 * r, 0), (0.42 * r, 0.35 * h * r), (0.20 * r, 0.7 * h * r), (0, h * r)], c, 6, pattern=255)

    def person(self, at, turn=0.0, shirt=CANVAS, legs=(0.20, 0.14, 0.08), hat=STRAW, h=5.0, skin=1, arms=((0.5, 0.2, -0.9), (-0.5, 0.2, -0.9)), step=0.15, sit=False):
        """A small figure; arms = where the hands point from the shoulders (right, left); it looks to -y"""
        with self.put(at, turn, h / 5.0):
            z = 1.0 if sit else 2.15
            for s in (-1, 1):
                foot = (s * 0.35, -1.6, 0.95) if sit else (s * 0.38, s * step * 3, 0.15)
                self.tube([(s * 0.30, 0, z), ((s * 0.34, -0.9, 1.15) if sit else (s * 0.36, s * step - 0.12, 1.15)), foot], (0.36, 0.31, 0.26), legs, 5)
                self.ball((foot[0], foot[1] - 0.18, foot[2] + 0.02), 0.32, (0.08, 0.05, 0.03), 4, squash=0.6)
            self.lathe((0, 0, z - 0.15), [(0.50, 0), (0.56, 0.35), (0.66, 1.2), (0.45, 1.6), (0.16, 1.75)], shirt, 7, squash=0.72)
            for (dx, dy, dz) in arms:
                s = np.sign(dx)
                a = np.array((s * 0.62, 0, z + 1.25))
                d = np.array((dx, dy, dz)) / np.linalg.norm((dx, dy, dz))
                self.tube([a, a + d * 0.75 + (s * 0.12, 0, 0), a + d * 1.55], (0.24, 0.20, 0.17), [shirt, shirt, SKIN[skin]], 5)
            self.ball((0, -0.03, z + 2.12), 0.50, SKIN[skin], 6, squash=1.1)
            if hat is not None:
                self.lathe((0, 0, z + 2.30), [(1.0, 0.0), (0.56, 0.10), (0.50, 0.50), (0, 0.62)], hat, 8)
            else:
                self.ball((0, 0.09, z + 2.27), 0.52, (0.04, 0.025, 0.015), 7, squash=0.9)

    def block(self, at, size, turn=0.0, color=STONE, **k):
        """A small stone block (the joints of pattern 2 are too wide for small things)"""
        self.stone(at, size, turn, color, id=3, **k)

    def boxed(self, at, s, color=BOARD, turn=0.0):
        """A wooden box with bands"""
        self.box(at, (s, s, s * 0.8), color, turn, pattern=3)
        for z in (0.06, 0.62):
            self.box((at[0], at[1], at[2] + z * s), (s * 1.06, s * 1.06, s * 0.13), np.asarray(color) * 0.6, turn, pattern=3)


def many(a, b, k):
    return np.linspace(a, b, k)


# ---- row 0: small things beside the paper
def mushrooms(b):
    b.patch(5.2, 4.2, MOSSY, 0.5, n=9)
    for x, y, h, r, lean in ((0.4, 0.6, 7.2, 3.0, 0.10), (-2.8, -0.6, 4.4, 1.9, -0.18), (2.7, -1.4, 3.2, 1.4, 0.25), (-0.6, -2.4, 2.0, 0.9, 0.0)):
        with b.put((x, y, 0.2), 0, 1, 0, lean):
            b.lathe((0, 0, 0), [(r * 0.38, 0), (r * 0.22, h * 0.4), (r * 0.25, h * 0.72)], (0.82, 0.74, 0.56), 7)
            b.lathe((0, 0, h * 0.66), [(r * 0.25, 0.1), (r * 0.98, -0.05), (r, 0.12 * r), (r * 0.80, 0.52 * r), (r * 0.42, 0.78 * r), (0, 0.86 * r)], (0.74, 0.06, 0.03), 10, rough=0.3, coat=0.4)
            for i in range(5 if r > 1.2 else 2):
                a, q = i * 2.4, 0.35 + 0.12 * (i % 4)
                b.ball((r * q * math.cos(a), r * q * math.sin(a), h * 0.66 + r * (0.86 - 0.62 * q * q)), r * 0.14, (0.92, 0.88, 0.74), 4, squash=0.5)
    b.tufts(12, 4.6, 3.6, 2.0)


def frog(b):
    """A tree frog on a big wet stone"""
    b.rock((0, 0.4, 0.5), 3.6, (0.36, 0.33, 0.26), 0.48, 10)
    G, L = (0.10, 0.42, 0.03), (0.72, 0.74, 0.35)
    with b.put((0, 0, 1.9), 0.35, 1.0):
        b.tube([(0, 2.2, 0.5), (0, 1.5, 1.1), (0, 0.2, 1.8), (0, -1.1, 2.3), (0, -2.0, 2.2), (0, -2.5, 1.9)], (0.1, 1.0, 1.45, 1.25, 0.95, 0.1), [G, G, G, G, G, G], 9, rough=0.25, coat=0.5)
        b.ball((0, -0.75, 1.55), 1.18, L, 8, squash=0.8, rough=0.3)
        for s in (-1, 1):
            b.ball((s * 0.80, -1.45, 3.05), 0.56, G, 8, rough=0.25)
            b.ball((s * 1.02, -1.66, 3.12), 0.44, (0.85, 0.25, 0.02), 8, rough=0.1, coat=1.0)
            b.ball((s * 1.22, -1.94, 3.14), 0.20, (0.01, 0.01, 0.01), 6, rough=0.1)
            b.tube([(s * 1.0, 1.3, 1.0), (s * 2.5, 0.2, 1.6), (s * 2.1, 1.5, 0.35), (s * 2.9, 0.2, 0.1)], (0.65, 0.48, 0.34, 0.22), G, 6, rough=0.25)
            b.tube([(s * 1.0, -0.9, 1.7), (s * 1.9, -1.1, 1.0), (s * 1.6, -2.0, 0.0)], (0.45, 0.32, 0.22), G, 6, rough=0.25)
            for x, y in ((s * 1.2, -2.5), (s * 1.8, -2.6), (s * 2.6, -0.5), (s * 3.3, -0.3)):
                b.ball((x, y, 0.05), 0.24, (0.90, 0.38, 0.03), 5, squash=0.6)
    b.tufts(8, 3.9, 3.4, 1.8, ring=0.9)


def idol(b):
    """A small golden figure that sits on a carved stone; it can be known from every side: big ears, a nose, arms on the knees, a headdress in steps, a plait down the back"""
    with b.put(big=0.80):
        b.block((0, 0, 0), (6.2, 5.8, 1.1), 0, STONE)
        b.block((0, 0, 1.1), (5.0, 4.7, 0.8), 0, PALE)
        first, k = len(b.v), dict(rough=0.42, metal=0.45)
        D, R = (0.62, 0.34, 0.05), (0.60, 0.08, 0.04)
        b.lathe((0, 0.2, 1.9), [(1.5, 0), (1.6, 0.6), (1.15, 1.8), (1.5, 2.7), (0.7, 3.2)], GOLD, 10, squash=0.78, **k)
        b.lathe((0, 0.2, 4.3), [(1.62, 0), (1.72, 0.25), (1.2, 0.6)], TEAL, 10, squash=0.82, rough=0.4)
        for s in (-1, 1):
            b.tube([(s * 0.8, 0.3, 2.3), (s * 1.95, -0.7, 2.6), (s * 1.3, -1.7, 2.25), (s * 0.2, -1.75, 2.2)], (0.6, 0.62, 0.5, 0.36), GOLD, 6, **k)
            b.tube([(s * 1.35, 0.2, 4.5), (s * 2.15, 0.15, 3.6), (s * 1.75, -1.0, 3.1)], (0.45, 0.42, 0.34), GOLD, 6, **k)
            b.bar((s * 2.0, 0.17, 3.95), (s * 1.8, 0.18, 4.2), 0.55, TEAL, 6, rough=0.4)
            b.bar((s * 1.3, 0.25, 6.2), (s * 2.0, 0.25, 6.2), 0.95, GOLD, 10, **k)                 # ears: a disc with a ring and a stud
            for x, r, c in ((2.0, 0.95, D), (2.04, 0.66, TEAL), (2.08, 0.30, GOLD)):
                b.fan((s * x, 0.25, 6.2), (s, 0, 0), r, c, 10, pattern=0, rough=0.4)
                b.fan((s * 1.29, 0.25, 6.2), (-s, 0, 0), r, c, 10, pattern=0, rough=0.4)
            b.box((s * 0.68, -1.42, 6.15), (0.95, 0.25, 0.75), (0.93, 0.88, 0.70), bottom=True)
            b.box((s * 0.62, -1.53, 6.25), (0.40, 0.2, 0.48), (0.02, 0.02, 0.02), bottom=True)
            b.box((s * 0.70, -1.50, 6.92), (1.15, 0.5, 0.24), D, bottom=True)
        b.box((0, 0, 4.9), (2.75, 2.7, 2.4), GOLD, bottom=True, **k)
        b.box((0, -1.55, 5.65), (0.62, 0.95, 1.15), GOLD, taper=0.55, bottom=True, **k)
        b.box((0, -1.42, 5.08), (1.5, 0.5, 0.42), R, bottom=True)
        for z, w, h, c in ((7.2, 3.5, 0.55, R), (7.75, 3.1, 0.7, GOLD), (8.45, 2.45, 0.35, TEAL), (8.8, 2.1, 0.7, GOLD), (9.5, 1.3, 0.75, GOLD)):         # steps, the same from all sides
            b.box((0, 0.1, z), (w, w * 0.92, h), c, bottom=True, **(k if c is GOLD else dict(rough=0.5)))
        for i in range(4):
            b.box((0, 1.35, 6.2 - i * 1.0), (1.6 - 0.2 * i, 0.95 - 0.06 * i, 1.0), (R, GOLD, TEAL, GOLD)[i], bottom=True)
        for a in b.v[first:]:                                       # the warm stones around throw light on it
            a["light"][:, :3] *= (1.3, 1.12, 0.8)
        b.tufts(7, 3.5, 3.2, 1.6, ring=0.9)


def hibiscus(b):
    """One big flower that has fallen, with its leaves"""
    for a, l in ((0.5, 5.6), (2.7, 5.4), (4.5, 5.0)):
        t = many(0, 1, 6)
        w = 1.55 * np.sin(math.pi * np.clip(t * 0.93 + 0.05, 0, 1)) ** 0.8
        d, s = np.array((math.cos(a), math.sin(a), 0)), np.array((-math.sin(a), math.cos(a), 0))
        m = d * l * t[:, None] + np.outer(0.35 + 0.8 * np.sin(math.pi * t), (0, 0, 1))
        b.surface(np.stack([m - s * w[:, None] + (0, 0, 0.3), m, m + s * w[:, None] + (0, 0, 0.3)], 1), np.repeat(np.repeat(np.array([[(0.05, 0.20, 0.02)]]), 6, 0), 3, 1) * np.array((1, 1.7, 1))[None, :, None], rough=0.3, pattern=39, id=1, shade=np.full(18, 0.95))
    with b.put((0, 0, 1.0), 0.2, 1.0, 0.45, 0.0):
        for i in range(5):
            a = i * TAU / 5
            t, u = np.meshgrid(many(0, 1, 6), many(-1, 1, 5), indexing="ij")
            w = (0.35 + 2.1 * np.sin(math.pi * np.clip(t * 0.72, 0, 1))) * u
            r, z = 4.6 * t * (1 - 0.10 * u * u), 2.5 * np.sin(t * 2.2) + 0.30 * np.cos(u * 6) * t + 0.12 * i / 5
            c = np.array((0.88, 0.10, 0.02)) * (0.55 + 0.5 * t)[..., None] + np.array((0.10, 0.30, 0.02)) * (t ** 2)[..., None]
            b.surface(np.stack([r * math.cos(a) - w * math.sin(a), r * math.sin(a) + w * math.cos(a), z], 2), c, rough=0.5, shade=np.full(t.shape, 1.0))
        b.tube([(0, 0, 0.2), (0.1, 0, 2.2), (0.5, -0.3, 4.6)], (0.32, 0.24, 0.20), (0.95, 0.60, 0.10), 5)
        for i in range(8):
            a = i * 2.4
            b.ball((0.35 + 0.45 * math.cos(a), -0.2 + 0.45 * math.sin(a), 3.4 + i * 0.16), 0.20, (0.98, 0.78, 0.16), 4)


def cairn(b):
    """Flat stones on each other, moss and a small fern"""
    z = 0.0
    for r, x, c in ((3.6, 0, (0.30, 0.30, 0.27)), (2.8, 0.3, (0.46, 0.40, 0.30)), (2.1, -0.2, (0.22, 0.24, 0.25)), (1.5, 0.15, (0.52, 0.46, 0.35)), (0.9, 0, (0.40, 0.22, 0.13))):
        b.ball((x, 0, z + r * 0.42), r, c, 10, squash=0.44, bumps=0.10, pattern=3, rough=0.85)
        z += r * 0.76
    b.rock((3.4, -1.6, 0.4), 1.3, n=6)
    b.fern((-3.2, 0.8, 0.0), 2.1, GREENS[1], 5)
    b.tufts(8, 3.8, 3.0, 1.5, ring=0.8)


def snail(b):
    S = (0.62, 0.46, 0.25)
    b.tube([(0, 4.4, 0.1), (0, 3.0, 0.45), (0, 0, 0.75), (0, -2.6, 0.8), (0, -3.9, 1.5), (0, -4.6, 2.5), (0, -4.9, 2.9)], (0.1, 0.65, 1.1, 1.05, 0.85, 0.70, 0.1), S, 8, rough=0.3, coat=0.5)
    for s in (-1, 1):
        b.tube([(s * 0.35, -4.4, 2.7), (s * 0.7, -5.0, 4.2)], (0.17, 0.12), S, 5, rough=0.3)
        b.ball((s * 0.7, -5.0, 4.3), 0.26, (0.03, 0.02, 0.02), 6, rough=0.1)
    t = many(0, 1, 34)                                             # the house: a tube that winds outwards
    a, r = t * TAU * 2.4, 0.15 + 2.35 * t ** 1.3
    way = np.stack([0.95 * (1 - t), 0.9 + r * np.cos(a + 0.6), 3.5 + r * np.sin(a + 0.6)], 1)
    c = np.where((np.arange(34) % 4 < 2)[:, None], (0.58, 0.22, 0.05), (0.86, 0.60, 0.25))
    b.tube(way, 0.28 + 1.15 * t ** 1.2, c, 8, rough=0.3, coat=0.6)
    b.ball((0.35, 0.9, 3.5), 1.15, (0.46, 0.16, 0.04), 8, rough=0.3, coat=0.6)


def butterfly(b):
    """On a leaf that stands up"""
    b.broad((0, 1.2, 0), 4.2, GREENS[1], 5)
    b.tube([(0, 1.0, 0), (0.1, 0.4, 2.6), (0, -0.6, 4.8)], (0.22, 0.18, 0.14), GREENS[0], 5)
    b.leaves([(0, 1.0, 4.5)], [(0, -1, 0.05)], [(0, 0.1, 1)], 5.4, 3.0, (0.16, 0.36, 0.03), 1.0, 0.05)
    with b.put((0, -0.9, 5.05), 0.5, 1.0, -0.25):
        b.tube([(0, 1.6, 0.0), (0, 0.4, 0.18), (0, -0.8, 0.2), (0, -1.3, 0.2)], (0.08, 0.17, 0.24, 0.05), (0.03, 0.02, 0.02), 6)
        for s in (-1, 1):
            b.tube([(0, -1.1, 0.3), (s * 0.5, -1.9, 0.9)], (0.05, 0.05), (0.03, 0.02, 0.02), 3)
            for edge, big, c, up in ((((0, -0.7), (0.9, -2.3), (2.9, -2.5), (3.3, -1.4), (2.2, 0.0), (0, 0.1)), 1.0, (0.02, 0.02, 0.03), 0), (((0, -0.7), (0.9, -2.3), (2.9, -2.5), (3.3, -1.4), (2.2, 0.0), (0, 0.1)), 0.80, (0.03, 0.30, 0.80), 0.06), (((0, 0.1), (1.9, 0.1), (2.7, 1.2), (1.9, 2.5), (0.9, 2.0)), 1.0, (0.02, 0.02, 0.03), 0), (((0, 0.1), (1.9, 0.1), (2.7, 1.2), (1.9, 2.5), (0.9, 2.0)), 0.76, (0.95, 0.50, 0.04), 0.06)):
                q = np.array(edge)
                m = q.mean(0)
                q = m + (q - m) * big
                for up_ in ((up, -up) if up else (0,)):
                    V = np.column_stack([s * q[:, 0], q[:, 1], 0.2 + q[:, 0] * 0.62 + up_])
                    b.add(V, np.tile((-s * 0.4, 0, 1.0), (len(q), 1)), [(0, i, i + 1) for i in range(1, len(q) - 1)], c, rough=0.4, shade=1.0)


def pot(b):
    """An old painted pot, a piece broken out, sherds beside it"""
    with b.put((-0.6, 0.6, 0.0), 0, 1.0, 0.0, 0.10):
        q = [(1.6, 0), (2.5, 1.2), (3.1, 2.7), (2.95, 3.9), (2.2, 5.2), (1.5, 6.0), (1.45, 6.6), (2.0, 7.2)]
        for i, (lo, hi) in enumerate(zip(q, q[1:])):
            b.lathe((0, 0, 0), [lo, hi], (CLAY, CLAY, (0.86, 0.74, 0.50), (0.07, 0.05, 0.04), CLAY, CLAY, CLAY)[i], 14, pattern=3, rough=0.7)
        b.lathe((0, 0, 7.15), [(2.0, 0), (1.5, -0.2), (0, -1.0)], (0.03, 0.02, 0.015), 12, rough=1.0)
        for i in range(8):                                          # a painted band of steps
            a = i * TAU / 8
            for r, z in ((3.10, 2.75), (3.06, 3.2)):
                b.box((r * math.cos(a), r * math.sin(a), z), (0.12, 0.9 if z < 3 else 0.45, 0.45), (0.07, 0.05, 0.04), a, rough=0.7)
        for s in (-1, 1):
            b.tube([(s * 1.4, 0, 6.3), (s * 2.7, 0, 6.2), (s * 2.6, 0, 4.7)], (0.28, 0.30, 0.28), CLAY, 6, pattern=3)
    for x, y, a, s in ((3.6, -1.6, 0.4, 1.1), (2.4, -3.0, 2.2, 0.8), (4.4, 0.4, 4.0, 0.7)):
        with b.put((x, y, 0.12), a, s, 0.2, 0.25):
            b.lathe((0, 0, 0), [(1.3, 0), (0.6, 0.4), (0, 0.5)], CLAY, 5, smooth=False, pattern=3)
    b.tufts(9, 4.0, 3.2, 1.7, ring=0.8)


def compass(b):
    """A brass compass with its lid open, on a rolled map"""
    b.quad([(-5, -3.2, 0.25), (4.6, -3.6, 0.2), (5.0, 3.0, 0.3), (-4.7, 3.4, 0.25)], (0.72, 0.56, 0.32), pattern=4)
    for y, s in ((3.3, 1), (-3.4, -1)):
        b.bar((-4.9, y, 0.55), (4.9, y * 0.95, 0.55), 0.55, (0.66, 0.50, 0.27), 8)
    for i in range(8):                                              # the way to the treasure
        x = -4.0 + i * 0.95
        b.box((x, 1.9 + 0.7 * math.sin(i), 0.27), (0.55, 0.18, 0.03), (0.35, 0.05, 0.02), 0.6 * math.cos(i))
    for a in (0.8, -0.8):
        b.box((3.9, 1.7, 0.30), (1.5, 0.28, 0.03), (0.60, 0.04, 0.02), a)
    k = dict(rough=0.25, metal=1.0)
    B = (0.85, 0.52, 0.16)
    with b.put((-0.4, -0.7, 0.35), 0.4):
        b.lathe((0, 0, 0), [(2.5, 0), (2.75, 0.3), (2.75, 1.0), (2.45, 1.15), (2.35, 0.95)], B, 18, smooth=False, **k)
        b.fan((0, 0, 0.96), (0, 0, 1), 2.35, (0.86, 0.82, 0.68), 18, pattern=0, rough=0.4)
        for i in range(12):
            a = i * TAU / 12
            b.box((1.95 * math.cos(a), 1.95 * math.sin(a), 0.97), (0.55 if i % 3 == 0 else 0.28, 0.13, 0.03), (0.05, 0.04, 0.03), a)
        for s, c in ((1, (0.72, 0.04, 0.02)), (-1, (0.10, 0.12, 0.14))):
            b.add([(0, 1.65 * s, 1.12), (0.34, 0, 1.12), (-0.34, 0, 1.12)], np.tile((0, 0, 1.0), (3, 1)), [(0, 1, 2)], c)
        b.ball((0, 0, 1.15), 0.24, B, 6, **k)
        with b.put((0, 2.7, 0.9), 0, 1, 1.25):
            b.lathe((0, 2.65, 0), [(2.7, 0), (2.7, 0.35), (2.0, 0.6), (0, 0.65)], B, 18, **k)
        b.tube([(0.6 * math.cos(a), -3.3 + 0.6 * math.sin(a), 0.6) for a in many(0, TAU, 9)], 0.14, B, 4, **k)


def bananas(b):
    Y = (0.92, 0.62, 0.05)
    for row, (k, l, z) in enumerate(((6, 1.0, 0.4), (5, 0.88, 1.5))):
        for i in range(k):
            a = -math.pi / 2 + (i - (k - 1) / 2) * 0.34
            t = many(0, 1, 7)
            r = 0.5 + 6.4 * l * t
            Q = np.stack([r * np.cos(a), 3.4 + r * np.sin(a), z - 0.25 + 2.6 * (1 - t) ** 2 * (1.15 - row * 0.1) + 2.0 * t ** 3], 1)
            c = np.array([Y] * 7) * (1 - 0.10 * (i % 2))
            c[-1], c[0] = (0.10, 0.07, 0.03), (0.45, 0.50, 0.06)
            b.tube(Q, np.array((0.36, 0.62, 0.86, 0.92, 0.80, 0.45, 0.12)), c, 6, rough=0.45)
    b.tube([(0, 3.1, 2.0), (0, 4.0, 3.5), (0.5, 4.5, 4.9)], (0.95, 0.5, 0.42), (0.40, 0.40, 0.07), 6)


def lantern(b):
    k = dict(rough=0.45, metal=1.0)
    R = (0.55, 0.06, 0.03)
    b.lathe((0, 0, 0), [(2.6, 0), (2.7, 0.5), (2.2, 1.4), (1.5, 1.7)], R, 12, rough=0.4, coat=0.5)
    b.lathe((0, 0, 1.7), [(1.25, 0), (1.75, 1.2), (1.6, 2.4), (1.05, 3.4)], (1.7, 0.92, 0.28), 12, pattern=255)
    b.lathe((0, 0, 5.0), [(1.7, 0), (1.75, 0.35), (1.0, 0.9), (0.95, 1.5), (0.4, 1.9), (0, 2.0)], R, 12, rough=0.4, coat=0.5)
    for s in (-1, 1):
        b.tube([(s * 2.3, 0, 0.9), (s * 2.35, 0, 3.2), (s * 1.5, 0, 5.5)], 0.18, IRON, 5, **k)
    for i in range(4):
        a = i * TAU / 4 + 0.78
        b.tube([(1.45 * math.cos(a), 1.45 * math.sin(a), 1.7), (1.95 * math.cos(a), 1.95 * math.sin(a), 3.2), (1.3 * math.cos(a), 1.3 * math.sin(a), 5.1)], 0.09, IRON, 4, **k)
    b.tube([(2.3 * math.cos(a), 0.5 + 0.2 * math.sin(a), 5.2 + 3.4 * math.sin(a)) for a in many(0, math.pi, 10)], 0.13, IRON, 4, **k)
    b.tufts(6, 3.0, 2.8, 1.2, ring=0.9)


def chest(b):
    """A little chest full of coins"""
    b.box((0, 0, 0), (6.6, 4.2, 2.8), BOARD, pattern=3, rough=0.7)
    for x in (-2.7, 0, 2.7):
        b.box((x, 0, 0), (0.7, 4.4, 2.95), (0.45, 0.28, 0.08), rough=0.35, metal=1.0)
    a = many(0, math.pi, 7)
    with b.put((0, 2.1, 2.9), 0, 1.0, 1.05):
        Q = np.stack([np.array([(x, 2.1 - 2.1 * math.cos(q) - 4.2, 1.7 * math.sin(q)) for q in a]) for x in (-3.3, 3.3)], 0)
        b.surface(Q + (0, 4.2, 0), BOARD, out=(0, 2, 0), pattern=3, rough=0.7)
        for x in (-2.7, 0, 2.7):
            b.surface(np.stack([np.array([(x + s * 0.35, 2.1 - 2.2 * math.cos(q), 1.8 * math.sin(q)) for q in a]) for s in (-1, 1)], 0), (0.45, 0.28, 0.08), out=(0, 2, 0), rough=0.35, metal=1.0)
        for x in (-3.3, 3.3):
            V = np.array([(x, 2.1 - 2.1 * math.cos(q), 1.7 * math.sin(q)) for q in a])
            b.add(V, np.tile((np.sign(x), 0, 0), (7, 1)), [(0, i, i + 1) for i in range(1, 6)], np.asarray(BOARD) * 0.8, pattern=3)
    b.ball((0, 0, 2.5), 2.9, GOLD, 12, squash=0.40, bumps=0.03, rough=0.3, metal=1.0)
    g = b.rng
    for i in range(16):
        x, y = (g.uniform(-2.6, 2.6), g.uniform(-1.6, 1.2)) if i < 9 else (g.uniform(-5, 4.6), g.uniform(-4.8, -2.7))
        z = 2.7 + 1.0 * (1 - (x / 3) ** 2) if i < 9 else 0.03
        with b.put((x, y, z), g.uniform(0, 6), 1.0, g.uniform(-0.5, 0.5) * (i < 9), 0):
            b.cylinder((0, 0, 0), 0.62, 0.16, GOLD, 7, rough=0.25, metal=1.0)
    b.ball((1.4, -0.7, 3.8), 0.55, (0.70, 0.03, 0.03), 6, rough=0.05, coat=1.0)
    b.ball((-1.5, -0.4, 3.75), 0.48, (0.02, 0.40, 0.18), 6, rough=0.05, coat=1.0)


def pineapple(b):
    q = many(0, 1, 7)
    for i in range(6):
        r = lambda t: 2.15 * math.sin(math.pi * (0.16 + 0.70 * t)) ** 0.6
        b.lathe((0, 0, 0.1 + i * 0.85), [(r(i / 6), 0), (r((i + 0.5) / 6) + 0.28, 0.42), (r((i + 1) / 6), 0.85)], (0.74, 0.40, 0.05) if i % 2 else (0.86, 0.52, 0.07), 10, smooth=False, turn=i * 0.31, pattern=3)
    g = b.rng
    for i in range(24):
        a, u = i * 2.4, 0.35 + 1.0 * i / 24
        b.leaves([(0.5 * math.cos(a) * (1.4 - u), 0.5 * math.sin(a) * (1.4 - u), 5.1)], [(math.cos(a) * (1.35 - u), math.sin(a) * (1.35 - u), u)], [(math.cos(a), math.sin(a), 0.5)], 2.2 + 1.6 * u, 0.85, np.array((0.07, 0.27, 0.05)) * g.uniform(0.8, 1.5), 0.95, 0.10)
    for x, y, a in ((3.0, -1.0, 0.2), (3.3, 0.9, 1.2)):             # two slices
        with b.put((x, y, 0.0), a):
            b.cylinder((0, 0, 0), 1.35, 0.5, (0.66, 0.40, 0.06), 10)
            b.fan((0, 0, 0.52), (0, 0, 1), 1.15, (0.96, 0.78, 0.20), 10, pattern=0, rough=0.4)


def beetle(b):
    """A shining beetle that climbs over a mossy stone"""
    b.rock((0.3, 0.6, 0.3), 3.9, (0.30, 0.28, 0.22), 0.50, 10)
    k = dict(rough=0.18, coat=1.0)
    with b.put((0, -0.1, 2.25), 0.5, 1.0, -0.10):
        C = (0.02, 0.24, 0.16)
        for s in (-1, 1):
            t, u = np.meshgrid(many(0, 1, 7), many(0, 1, 5), indexing="ij")
            w = 1.75 * np.sin(math.pi * (0.10 + 0.86 * t)) ** 0.6
            b.surface(np.stack([s * (0.05 + w * np.sin(u * 1.55)), -0.9 + 4.0 * t, 0.25 + 1.45 * np.cos(u * 1.5) * np.sin(math.pi * (0.12 + 0.82 * t)) ** 0.5], 2), C, shade=np.full(t.shape, 1.0), out=(0, 1, 0), **k)
            for i, y in enumerate((-1.3, 0.4, 1.8)):
                e = (-0.9, 0.1, 0.9)[i]
                b.tube([(s * 1.0, y, 0.6), (s * 2.3, y + e * 0.6, 1.15), (s * 2.8, y + e * 1.4, -0.3 - 0.2 * i)], (0.17, 0.15, 0.08), (0.05, 0.03, 0.02), 4)
            b.tube([(s * 0.35, -2.5, 0.8), (s * 0.95, -3.6, 1.3), (s * 0.25, -4.5, 1.7)], (0.22, 0.20, 0.06), (0.05, 0.03, 0.02), 5, **k)
        b.ball((0, -1.35, 0.75), 1.25, (0.55, 0.26, 0.03), 9, squash=0.62, **k)
        b.ball((0, -2.35, 0.65), 0.72, (0.05, 0.03, 0.02), 8, squash=0.7, **k)
    b.tufts(10, 4.2, 3.8, 1.8, ring=0.85)


def helmet(b):
    """An explorer's hat, field glasses beside it"""
    H = (0.72, 0.58, 0.36)
    with b.put((-1.0, 0.8, 0.0), 0.3, 1.0, -0.06):
        b.lathe((0, 0, 0.1), [(3.0, 0.7), (4.5, 0.0), (4.6, 0.15), (3.1, 1.0), (2.9, 2.6), (2.0, 3.8), (0.8, 4.3), (0, 4.35)], H, 16, squash=1.0, pattern=4, rough=0.9)
        b.lathe((0, 0, 1.0), [(3.14, 0), (3.10, 0.75)], (0.24, 0.12, 0.05), 16)
        b.ball((0, 0, 4.5), 0.35, H, 6)
    with b.put((3.0, -3.0, 0.75), -0.5, 1.0):
        for s in (-1, 1):
            b.tube([(s * 0.95, 1.1, 0), (s * 0.95, 0.2, 0), (s * 1.0, 0.1, 0), (s * 1.0, -1.3, 0)], (0.45, 0.50, 0.72, 0.78), (0.035, 0.045, 0.03), 9, rough=0.5)
            b.fan((s * 1.0, -1.31, 0), (0, -1, 0), 0.66, (0.03, 0.10, 0.12), 9, pattern=0, rough=0.05, coat=1.0)
            b.fan((s * 0.95, 1.11, 0), (0, 1, 0), 0.45, (0.02, 0.02, 0.02), 8, pattern=0)
        b.bar((-0.8, 0.1, 0.1), (0.8, 0.1, 0.1), 0.28, (0.035, 0.045, 0.03), 6)


def gecko(b):
    """A spotted gecko on a branch"""
    b.tube([(-5.6, 0.9, 0.6), (-2.5, 0.3, 1.1), (1, -0.2, 1.2), (3.4, 0.4, 1.7), (5.4, 0.2, 2.9)], (0.75, 0.9, 0.85, 0.65, 0.35), BARK, 7, pattern=39, id=4)
    b.fan((-5.6, 0.9, 0.6), (-1, 0.2, -0.15), 0.76, (0.55, 0.38, 0.18), 7, pattern=3)
    b.leaves([(3.4, 0.4, 2.2), (5.3, 0.2, 2.9), (-4.6, 0.8, 1.3)], [(0.3, -1, 0.8), (1, 0.4, 0.8), (-0.6, -1, 0.7)], [(0, 0, 1)] * 3, 2.6, 1.4, GREENS[3], 1.0)
    G, Y = (0.90, 0.40, 0.03), (0.98, 0.72, 0.12)
    t = many(0, 1, 13)
    Q = np.stack([-4.9 + 8.6 * t, 0.2 - 0.9 * np.sin(t * 5.5) * (1 - t) - 0.2 * t, 2.15 + 0.35 * np.sin(math.pi * t)], 1)
    c = np.array([G if i % 2 else Y for i in range(13)])
    b.tube(Q, np.array((0.08, 0.18, 0.28, 0.38, 0.55, 0.75, 0.84, 0.82, 0.62, 0.62, 0.78, 0.55, 0.08)), c, 8, rough=0.4)
    for s in (-1, 1):
        b.ball((2.75, -0.05 + s * 0.62, 2.75), 0.32, (0.02, 0.02, 0.02), 6, rough=0.05, coat=1.0)
        for x, d in ((1.2, 0.7), (-1.3, -0.6)):
            b.tube([(x, s * 0.4, 2.2), (x + d * 0.5, s * 1.3 - 0.1, 2.2), (x + d * 1.4, s * 1.15 - 0.1, 1.4)], (0.30, 0.22, 0.16), G, 5)
            for e in (-0.35, 0, 0.35):
                b.ball((x + d * 1.4 + e, s * 1.2 - 0.1, 1.35), 0.15, Y, 4)


# ---- row 1: plants, carved stones, things of the camp
def ferns(b):
    """Big leaves, ferns and a red plant around a mossy stone"""
    b.patch(13, 9, MOSSY, 0.5)
    b.rock((3.5, 1.5, 1.5), 4.6, n=10)
    b.broad((-3.5, 2.5, 0.2), 14, GREENS[1], 8)
    b.fern((6.5, -2.5, 0.2), 6.2, GREENS[3], 9)
    b.fern((-8, -3.0, 0.2), 4.6, GREENS[2], 7)
    b.broad((0.5, -4.0, 0.2), 4.8, (0.42, 0.06, 0.05), 7)
    for i, (x, y, h) in enumerate(((-6.0, 4.5, 17), (-1.8, 5.0, 19), (2.0, 4.6, 15.5))):          # hanging red and yellow flowers
        b.tube([(x, y, 0), (x + 0.6, y - 0.4, h * 0.7), (x + 2.0, y - 2.0, h), (x + 2.8, y - 3.4, h - 2.2), (x + 2.9, y - 3.7, h - 6)], 0.22, GREENS[0], 4)
        for k in range(5):
            s = 1 if k % 2 else -1
            p = (x + 2.7 + 0.03 * k, y - 3.2 - 0.12 * k, h - 1.4 - 1.05 * k)
            b.leaves([p, p], [(s, -0.2, 0.15), (s, -0.2, 0.0)], [(0, -1, 0.4)] * 2, (2.5 - 0.22 * k, 2.0 - 0.2 * k), 1.0, [(0.82, 0.04, 0.02), (0.96, 0.62, 0.05)], 1.0, 0.1)
    b.tufts(26, 12.5, 8.5, 3, ring=0.7)


def landing(b):
    """The hut of a fisherman on poles over a small pool, with a landing, a boat on a rope and fish that dry on a line"""
    b.patch(13.5, 10.5, MOSSY, 0.0, n=26, wild=0.08, up=(0.4, 0.5, 0.8, 0.95, -0.1))
    a, q = np.meshgrid(many(0, TAU, 25), many(0, 1, 4), indexing="ij")
    b.surface(np.stack([(11.0 + 0.6 * np.sin(4 * a)) * q * np.cos(a), -0.6 + (7.9 + 0.4 * np.sin(3 * a)) * q * np.sin(a), 1.05 + 0 * a], 2), (0.03, 0.15, 0.13), along=240 + 11 * q * np.cos(a), across=50 + 24 * q * np.sin(a), pattern=38, rough=0.1, shade=np.full(a.shape, 1.0))
    for x in (-8.4, -0.6):
        for y in (-1.6, 5.6):
            b.wood((x, y, 0.3), (x, y, 5.4), 0.42, BARK, 6)
    b.box((-4.5, 1.6, 5.2), (10.2, 10.6, 0.6), BOARD, pattern=3, bottom=True)
    hut(b, (-4.5, 3.0, 5.8), 3.9, 7.0, 7.4, (0.70, 0.50, 0.20), 0.12, n=8)
    for i in range(6):                                              # the landing: boards from the steps to the front
        b.box((3.4 + 1.25 * i, 0.6 - 0.15 * i, 2.5), (1.1, 4.0, 0.4), np.asarray(BOARD) * b.rng.uniform(0.85, 1.45), pattern=3, bottom=True)
    for x, y in ((3.6, -1.2), (3.6, 2.4), (9.6, -1.9), (9.6, 1.6)):
        b.wood((x, y, 0.3), (x, y, 4.4 if x > 9 else 2.6), 0.36, BARK, 6)
    for y in (-0.9, 2.1):                                           # steps up to the hut
        b.wood((3.5, y, 2.7), (0.5, y, 5.6), 0.24, BARK, 5)
    for i in range(3):
        b.box((2.8 - 0.8 * i, 0.6, 3.4 + 0.75 * i), (1.0, 3.2, 0.3), BOARD, pattern=3, bottom=True)
    with b.put((2.6, -5.4, 0.5), 0.14, 0.44):                       # the boat
        t, u = np.meshgrid(many(-1, 1, 11), many(-1, 1, 7), indexing="ij")
        w = 3.4 * (1 - np.abs(t) ** 2.6) ** 0.8 + 0.04
        V = np.stack([14 * t, w * np.sign(u) * np.abs(u) ** 0.75, 0.6 + 3.6 * np.abs(u) ** 2.4 + 3.2 * np.abs(t) ** 4 * (0.35 + 0.65 * np.abs(u))], 2)
        b.surface(V, (0.07, 0.36, 0.34), out=(0, 0, 9), pattern=3)
        b.surface(V * (0.97, 0.88, 1) + (0, 0, 0.4), (0.30, 0.17, 0.08), out=(0, 0, 0), pattern=3)
        for s in (-1, 1):
            b.tube(np.stack([14 * t[:, 0], s * w[:, 0], V[:, 0, 2]], 1), 0.35, (0.88, 0.78, 0.52), 4, pattern=3)
        for x in (-5, 4):
            b.box((x, 0, 3.0), (1.8, 5.4, 0.5), BOARD, pattern=3, bottom=True)
    b.rope((8.4, -4.4, 3.6), (9.6, -1.9, 4.0), 0.35, 0.12)
    b.person((6.4, -0.6, 2.9), -0.2, (0.70, 0.13, 0.05), arms=((0.5, -0.8, 0.1), (-0.4, -0.7, -0.3)), h=4.6)
    b.bar((5.8, -1.7, 5.3), (4.4, -4.6, 8.0), 0.10, STRAW, 4)
    b.wood((3.8, 4.2, 0.5), (3.8, 4.2, 9.2), 0.28)                 # fish on a line
    b.wood((10.8, 3.6, 0.3), (10.8, 3.6, 9.0), 0.28)
    b.rope((3.8, 4.2, 8.8), (10.8, 3.6, 8.6), 0.25, 0.10)
    for i, x in enumerate((4.9, 6.3, 7.7, 9.2)):
        with b.put((x, 4.1 - 0.085 * (x - 3.8), 7.2)):
            b.ball((0, 0, 0), 0.52, ((0.45, 0.56, 0.58), (0.86, 0.46, 0.16))[i % 2], 6, squash=1.9, rough=0.35)
            b.leaves([(0, 0, -0.7)], [(0, 0, -1)], [(0, -1, 0)], 0.9, 0.9, (0.40, 0.44, 0.42), 1.0, 0, True)
    b.lamp((9.6, 1.6, 4.4), 0.55)
    b.flower((-8.6, -4.6, 1.1), 0.5, 1.2, (0.94, 0.84, 0.60))
    for x, y in ((-7.6, -5.0), (-5.0, -6.2), (-9.4, -3.2)):
        b.fan((x, y, 1.2), (0.05, -0.1, 1), 1.2, (0.12, 0.34, 0.05), 8, pattern=21)
    b.fern((-11.4, 1.5, 0.3), 4.0, GREENS[1], 6)
    b.tufts(26, 12.6, 9.6, 3.0, ring=0.85, z=0.5)


def moon_face(b):
    """A long narrow face of pale weathered stone with moss on brow, nose and shoulders, quite another carver"""
    C, L, M = (0.60, 0.50, 0.35), (0.74, 0.62, 0.43), (0.30, 0.46, 0.07)
    b.patch(8.5, 7, MOSSY, 0.5)
    first = len(b.v)
    with b.put((0, 0.5, -0.6), 0.15, 1, -0.10, -0.07):
        b.block((0, 0, 0), (8.6, 7.4, 21.0), 0, C, taper=0.84)
        b.block((0, -0.6, 16.0), (9.4, 8.0, 2.2), 0, L, bottom=True, taper=0.96)
        b.box((0, -4.1, 7.4), (2.6, 3.2, 8.8), L, taper=0.5, pattern=39, id=3)
        b.block((0, -3.6, 3.6), (5.4, 1.7, 1.2), 0, L, bottom=True)
        b.block((0, -3.5, 2.2), (4.6, 1.5, 1.1), 0, L, bottom=True)
        for s in (-1, 1):
            b.box((s * 2.55, -3.32, 13.2), (2.5, 0.5, 2.3), (0.13, 0.10, 0.07))
            b.bar((s * 2.5, -3.4, 14.3), (s * 2.5, -3.75, 14.3), 0.62, (0.86, 0.78, 0.58), 8)
            b.fan((s * 2.5, -3.76, 14.3), (0, -1, 0), 0.62, (0.86, 0.78, 0.58), 8)
            b.block((s * 4.5, 0.4, 7.5), (1.2, 2.6, 8.0), 0, L, bottom=True)
            b.block((s * 4.7, 0.2, 6.2), (1.5, 1.6, 1.6), 0, OCHRE, bottom=True)
        for a in b.v[first:]:                                       # the sunny pavement in front throws warm light into its shade
            a["light"][:, :3] *= (1.9, 1.55, 1.05)
        for x, y, z, r, q in ((-2.6, -3.7, 18.3, 1.9, 0.30), (1.6, -3.9, 18.2, 1.5, 0.30), (4.0, -1.0, 18.2, 1.5, 0.35), (-3.4, 0.5, 21.0, 1.9, 0.35), (-3.4, -3.6, 0.9, 2.2, 0.6), (3.3, -3.6, 0.8, 1.7, 0.6)):
            b.ball((x, y, z), r, M, 8, squash=q, bumps=0.15, pattern=39, id=5, rough=0.95)       # cushions of moss
    b.clump((0.4, 1.0, 20.0), 3.4, GREENS[1], 34, 1.7, 0.4)
    b.ivy((3.4, -4.9, 18), 8)
    b.broad((-6.0, 1.5, 0), 5.5, GREENS[3], 6)
    b.broad((6.2, -1.5, 0), 4.0, GREENS[2], 6)
    b.tufts(16, 8, 6.6, 2.4, ring=0.7)


def totem(b):
    """A tall pole of three carved masks with wings"""
    b.patch(8.5, 7, EARTH, 0.4, kind=33)
    b.block((0, 0, 0), (7.4, 7.0, 1.8), 0.05, DARK)
    b.lathe((0, 0, 1.8), [(2.5, 0), (2.3, 21)], BOARD, 10, pattern=39, id=4)
    for i, (z, c, d) in enumerate(((2.0, (0.55, 0.09, 0.04), OCHRE), (8.6, (0.05, 0.32, 0.31), (0.86, 0.78, 0.58)), (15.2, OCHRE, (0.60, 0.08, 0.04)))):
        b.box((0, 0, z), (5.8, 5.4, 6.0), c, pattern=3, bottom=True, taper=(0.92, 1.0, 1.04)[i])
        b.box((0, 0, z + 6.0), (6.3, 5.9, 0.6), (0.86, 0.78, 0.58), bottom=True, pattern=3)
        for s in (-1, 1):
            b.box((s * 1.55, -2.85, z + 3.3), (1.9, 0.5, 1.7 if i != 1 else 1.2), (0.90, 0.84, 0.66), bottom=True)
            b.box((s * 1.45, -3.0, z + 3.45), (0.85, 0.5, 0.85), (0.02, 0.02, 0.02), bottom=True)
            with b.put((s * 1.6, -2.9, z + 5.1), 0, 1, 0, s * (0.35, -0.3, 0.1)[i]):
                b.box((0, 0, 0), (2.5, 0.8, 0.5), d, bottom=True)
        if i == 0:                                                  # teeth, a tongue, a beak
            b.box((0, -2.9, z + 0.8), (4.2, 0.6, 1.7), (0.03, 0.015, 0.01), bottom=True)
            for x in (-1.6, -0.55, 0.55, 1.6):
                b.box((x, -3.1, z + 1.65), (0.7, 0.5, 0.8), (0.92, 0.88, 0.74), bottom=True)
        elif i == 1:
            b.box((0, -2.9, z + 0.6), (2.6, 1.0, 1.4), (0.03, 0.015, 0.01), bottom=True)
            b.box((0, -3.3, z + 0.2), (1.4, 0.7, 1.2), (0.70, 0.08, 0.04), bottom=True)
            b.box((0, -3.1, z + 2.2), (1.3, 0.9, 1.5), d, taper=0.6, bottom=True)
        else:
            b.lathe((0, -2.4, z + 1.2), [(1.35, 0), (1.5, 1.2), (0.9, 2.8)], d, 7, squash=2.0)
    for s in (-1, 1):                                               # wings
        for k in range(5):
            c = ((0.05, 0.32, 0.31), (0.60, 0.08, 0.04), OCHRE, (0.05, 0.32, 0.31), (0.86, 0.78, 0.58))[k]
            with b.put((s * 2.6, 0.4, 19.6 - k * 1.05), 0, 1, 0, -s * (0.30 - 0.16 * k)):
                b.box((s * (3.4 - 0.35 * k), 0, 0), (7.0 - 0.7 * k, 0.6, 1.0), c, bottom=True, pattern=3)
    for k in range(5):
        b.leaves([((k - 2) * 1.0, 0.4, 21.6)], [((k - 2) * 0.35, 0, 1)], [(0, -1, 0.2)], 3.2 - 0.4 * abs(k - 2), 1.1, ((0.70, 0.08, 0.04), OCHRE)[k % 2], 1.0, 0)
    b.bush((-6.0, 2.0), 2.6)
    b.tufts(16, 8, 6.6, 2.4, ring=0.7)
    for x, y in ((3.9, -4.4), (5.2, -3.6)):                         # small gifts
        b.lathe((x, y, 0.2), [(0.7, 0), (1.0, 0.6), (0.6, 1.4), (0.7, 1.7)], CLAY, 8, pattern=3)


def fallen_log(b):
    """A hollow trunk with shelves of mushrooms and a red bird on it"""
    b.patch(20, 8.5, MOSSY, 0.5, wild=0.14)
    way = np.stack([many(-17, 14, 8), 1.5 * np.sin(many(0, 2.4, 8)), many(4.6, 3.6, 8)], 1)
    b.tube(way, (5.0, 4.7, 4.5, 4.3, 4.2, 4.1, 3.9, 3.6), BARK, 12, pattern=39, id=4, rough=0.9)
    d = way[0] - way[1]
    b.fan(way[0] + d * 0.002, d, 5.0, (0.52, 0.36, 0.18), 12, pattern=3)
    b.fan(way[0] + d * 0.02, d, 3.4, (0.02, 0.013, 0.008), 12, pattern=0)
    b.fan(way[-1] + (0.02, 0, 0), (1, 0, 0), 3.6, (0.52, 0.36, 0.18), 10, pattern=3)
    b.tube([(4, 1, 6), (7, 0, 11), (6.4, -1, 14)], (1.4, 0.9, 0.3), BARK, 6, pattern=39, id=4)
    b.tube([(7, 0, 11), (10, 0.6, 13.6)], (0.6, 0.2), BARK, 5, pattern=39, id=4)
    for x, z, r in ((-11, 5.4, 2.4), (-8.4, 3.6, 1.9), (-12.2, 2.9, 1.6), (-3.5, 5.6, 2.0), (-1.6, 3.9, 1.5), (9.5, 4.4, 1.7)):
        with b.put((x, -3.0 if x < 0 else -2.4, z)):
            b.lathe((0, 0, 0), [(0.2, -0.5), (r, 0), (r * 0.9, 0.35), (0, 0.5)], (0.86, 0.46, 0.10), 10, rough=0.6)
            b.lathe((0, 0, 0.02), [(r * 1.04, 0), (r * 1.0, 0.2)], (0.92, 0.84, 0.62), 10)
    for x in (-14, -6, 0.5, 11):
        b.clump((x, 1.4, 8.2 if x < 5 else 6.6), 2.2, GREENS[3 if x < -5 else 0], 16, 1.3, 0.45)
    b.fern((-3.5, 5.0, 0.2), 7, GREENS[1], 8)
    b.fern((15, -2.5, 0.2), 4.2, GREENS[3], 7)
    for x, y, h, r in ((3.2, -5.4, 3.4, 1.7), (5.4, -5.8, 2.2, 1.1), (1.3, -6.0, 1.7, 0.9)):
        b.lathe((x, y, 0.3), [(r * 0.34, 0), (r * 0.24, h)], (0.84, 0.78, 0.60), 6)
        b.lathe((x, y, 0.3 + h), [(r, -0.1), (r * 0.8, r * 0.5), (0, r * 0.8)], (0.72, 0.07, 0.03), 9, rough=0.3)
    b.parrot((6.4, -1.0, 15.0), -1.0, 6.2, FEATHERS[0])
    b.tufts(26, 19, 8, 2.8, ring=0.75)


def off_road(b):
    """A dusty open car with a spare wheel and luggage on its rack, a map on the bonnet"""
    G, D = (0.30, 0.32, 0.12), (0.03, 0.03, 0.028)
    b.patch(13.5, 8.5, EARTH, 0.35, kind=33)
    with b.put((0, 0.4, 0.2), 0.42):
        for x in (-4.9, 4.9):                                       # wheels with coarse tyres
            for s in (-1, 1):
                with b.put((x, s * 3.5, 1.75), 0, 1, math.pi / 2):
                    b.lathe((0, 0, -0.75), [(0.9, 0), (1.75, 0.1), (1.85, 0.75), (1.75, 1.4), (0.9, 1.5)], D, 14, rough=0.95)
                    for z, n in ((0.78, 1), (-0.78, -1)):
                        b.fan((0, 0, z), (0, 0, n), 0.95, (0.72, 0.66, 0.50), 8, pattern=0, rough=0.5)
        b.box((0, 0, 1.5), (15.0, 5.6, 1.0), D, bottom=True)
        b.box((-2.4, 0, 2.3), (9.4, 6.6, 2.5), G, bottom=True, coat=0.2, rough=0.5)
        b.box((4.9, 0, 2.3), (5.6, 5.6, 2.6), G, taper=0.94, coat=0.2, rough=0.5)
        for x in (-4.9, 4.9):
            for s in (-1, 1):
                b.box((x, s * 3.45, 3.55), (4.6, 1.7, 0.45), G, bottom=True, coat=0.2, rough=0.5)
        b.box((7.75, 0, 2.7), (0.25, 3.4, 1.9), D, bottom=True)
        for y in many(-1.4, 1.4, 6):
            b.box((7.92, y, 2.8), (0.16, 0.22, 1.7), (0.55, 0.52, 0.42), bottom=True)
        b.bar((8.2, -3.2, 1.9), (8.2, 3.2, 1.9), 0.38, (0.5, 0.5, 0.5), 6, metal=1.0, rough=0.4)
        for s in (-1, 1):
            b.bar((7.7, s * 2.25, 3.9), (8.1, s * 2.25, 3.9), 0.62, IRON, 9)
            b.fan((8.12, s * 2.25, 3.9), (1, 0, 0), 0.55, (1.5, 1.35, 0.95), 9, pattern=255)
        b.box((-2.2, 0, 4.4), (7.0, 5.6, 0.5), D)                   # seats, wheel, window, frame, rack
        for x, y in ((-0.4, -1.4), (-0.4, 1.4), (-4.2, 0)):
            b.box((x, y, 4.6), (1.6, 2.2 if x > -2 else 5.0, 0.8), (0.36, 0.18, 0.08))
            b.box((x - 0.9, y, 4.6), (0.6, 2.2 if x > -2 else 5.0, 2.4), (0.36, 0.18, 0.08))
        b.tube([(1.2 + 0.25 * math.sin(a), -1.4 + 0.85 * math.cos(a), 5.8 + 0.8 * math.sin(a)) for a in many(0, TAU, 9)], 0.12, D, 4)
        for s in (-1, 1):
            b.bar((2.3, s * 2.9, 4.6), (1.5, s * 2.9, 8.3), 0.24, G, 5)
            b.bar((-6.6, s * 2.9, 4.6), (-6.6, s * 2.9, 8.3), 0.24, G, 5)
            b.bar((-6.8, s * 2.9, 8.3), (1.6, s * 2.9, 8.3), 0.24, G, 5)
        b.quad([(2.25, -2.7, 4.9), (2.25, 2.7, 4.9), (1.6, 2.7, 8.0), (1.6, -2.7, 8.0)], (0.10, 0.17, 0.18), rough=0.06, coat=1.0)
        for x in many(-6.4, 1.2, 5):
            b.bar((x, -2.9, 8.45), (x, 2.9, 8.45), 0.18, IRON, 4)
        b.box((-4.6, 0.6, 8.6), (3.0, 3.6, 1.7), (0.42, 0.22, 0.09), pattern=3)
        b.box((-1.7, -0.8, 8.6), (2.2, 2.6, 1.3), CANVAS, 0.2, pattern=4)
        b.bar((-2.8, 1.8, 9.2), (0.9, 1.8, 9.2), 0.65, (0.14, 0.30, 0.31), 7, pattern=4)
        with b.put((-7.5, 0, 4.2), 0, 1, 0, math.pi / 2):
            b.lathe((0, 0, -0.6), [(0.8, 0), (1.65, 0.1), (1.7, 0.6), (1.6, 1.1), (0.8, 1.2)], D, 12, rough=0.95)
            b.fan((0, 0, -0.6), (0, 0, -1), 0.95, (0.72, 0.66, 0.50), 8, pattern=0)
        b.quad([(3.6, -1.9, 4.95), (6.6, -1.7, 4.95), (6.5, 1.0, 4.95), (3.7, 0.8, 4.95)], (0.86, 0.76, 0.52), pattern=4)
    b.person((5.4, -5.6, 0.2), 2.5, (0.62, 0.16, 0.05), (0.30, 0.24, 0.14), arms=((0.35, -0.9, 0.0), (-0.6, 0.0, -0.8)))
    b.boxed((-10.4, -2.6, 0.2), 2.6, turn=0.3)
    b.tufts(20, 13, 8, 2.6, ring=0.8)


def canoe(b):
    """A painted canoe that lies on two logs, paddles, a basket of fish"""
    b.patch(19, 7.5, (0.34, 0.27, 0.16), 0.4, wild=0.12, kind=33)
    for x in (-8, 8):
        b.bar((x, -4.5, 1.0), (x, 4.8, 1.0), 0.85, BARK, 7, pattern=39, id=4)
        b.fan((x, -4.52, 1.0), (0, -1, 0), 0.85, (0.55, 0.38, 0.18), 7, pattern=3)
    t, u = np.meshgrid(np.sort(np.concatenate([many(-1, 1, 13), many(-1, 1, 13)[1:-1] + 0.004])), many(-1, 1, 9), indexing="ij")
    w, rise = 3.0 * (1 - np.abs(t) ** 2.6) ** 0.8 + 0.04, 3.4 * np.abs(t) ** 4.0
    X, Y, Z = 16.5 * t + 1.0 * t * np.abs(t) ** 3, w * np.sign(u) * np.abs(u) ** 0.75, 1.8 + 3.7 * np.abs(u) ** 2.4 + rise * (0.35 + 0.65 * np.abs(u))
    c = np.where((np.abs(u) > 0.70)[..., None], np.where((np.floor((t + 1.0001) * 6 - 0.012) % 2 > 0)[..., None], (0.86, 0.74, 0.48), (0.60, 0.09, 0.04)), (0.40, 0.21, 0.09))
    b.surface(np.stack([X, Y, Z], 2), c, out=(0, 0, 9), pattern=3, rough=0.6)
    b.surface(np.stack([X * 0.97, Y * 0.88, Z + 0.35], 2), (0.17, 0.10, 0.05), out=(0, 0, 0), pattern=3, rough=0.8)
    for s in (-1, 1):
        b.tube(np.stack([X[:, 0], s * w[:, 0], Z[:, 0]], 1), 0.24, (0.30, 0.18, 0.08), 4, pattern=3)
    for x in (-7, 0, 7):
        b.box((x, 0, 4.4), (1.5, 4.8, 0.35), BOARD, pattern=3, bottom=True)
    for y, x0, a in ((-3.3, -3.0, 0.22), (-4.2, 3.0, -0.3)):        # paddles that lean on it
        p, q = np.array((x0, -5.8, 0.6)), np.array((x0 + 9 * a, -0.6, 9.4))
        b.bar(p, q, 0.22, STRAW, 5, pattern=3)
        with b.put(tuple(q)):
            b.leaves([(0, 0, -0.4)], [(q - p)], [(0, -1, 0.6)], 5.2, 2.0, (0.07, 0.34, 0.33), 1.0, 0)
    b.lathe((12.5, -5.2, 0.3), [(1.7, 0), (2.1, 1.2), (1.9, 2.4)], STRAW, 10, pattern=3)
    for i in range(3):
        b.ball((12.2 + 0.5 * i, -5.3 + 0.3 * i, 2.9), 0.8, (0.38, 0.46, 0.48), 7, squash=0.6, rough=0.25, coat=0.5)
    b.person((-13.5, -4.8, 0.2), 0.7, (0.10, 0.36, 0.34), arms=((0.7, -0.3, 0.7), (-0.5, -0.2, -0.8)))
    b.bush((15.8, 2.6), 2.8)
    b.tufts(26, 18.5, 7, 2.8, ring=0.8)


def monkey(b, at, turn=0.0, big=1.0, hang=False, fur=(0.32, 0.17, 0.07)):
    F, S = (0.76, 0.53, 0.34), fur
    with b.put(at, turn, big):
        b.tube([(0, 0, 0.0), (0, 0.05, 1.0), (0, 0, 2.2), (0, 0, 2.7)], (0.65, 0.95, 0.80, 0.3), S, 7, rough=0.9)
        b.ball((0, -0.42, 1.15), 0.72, F, 6, squash=1.2)
        b.ball((0, -0.1, 3.4), 0.95, S, 8, rough=0.9)
        b.ball((0, -0.62, 3.25), 0.66, F, 6, squash=0.85)
        for s in (-1, 1):
            b.ball((s * 1.0, 0, 3.45), 0.40, F, 5)
            b.ball((s * 0.28, -1.0, 3.62), 0.16, (0.01, 0.01, 0.01), 5, rough=0.1)
            if hang:
                b.tube([(s * 0.7, 0, 2.2), (s * 1.0, -0.1, 3.8), (s * 0.7, 0, 5.4)], (0.33, 0.26, 0.24), S, 5)
                b.tube([(s * 0.4, 0, 0.3), (s * 0.7, -1.1, 0.0), (s * 0.6, -0.9, -1.2)], (0.40, 0.32, 0.26), S, 5)
            else:
                b.tube([(s * 0.7, 0, 2.2), (s * 1.35, -0.5, 1.4), (s * 0.9, -1.3, 1.0)], (0.33, 0.26, 0.24), S, 5)
                b.tube([(s * 0.5, 0, 0.1), (s * 1.0, -1.3, 0.3), (s * 0.8, -1.7, -0.8)], (0.42, 0.34, 0.26), S, 5)
        b.tube([(0, 0.6, 0.3), (0, 1.8, -0.2), (0.3, 2.5, 1.0), (0.6, 2.2, 2.2), (0.8, 1.6, 2.0)], (0.24, 0.20, 0.18, 0.16, 0.10), S, 5)


def monkeys(b):
    """A bent old tree; one monkey swings on a board, one sits on the branch, one hangs"""
    b.patch(15, 7.5, MOSSY, 0.5)
    b.tube([(-11.5, 1, 0), (-11.8, 1, 5), (-10.6, 1, 11), (-6.5, 0.8, 16), (0, 0.5, 18.0), (7, 0.3, 17.6), (12.5, 0, 18.6)], (2.3, 1.7, 1.5, 1.35, 1.1, 0.8, 0.35), BARK, 9, pattern=39, id=4)
    for a in (0.6, 2.4, 3.9, 5.3):
        b.tube([(-11.6, 1, 2.0), (-11.6 + 2.4 * math.cos(a), 1 + 2.4 * math.sin(a), 0.9), (-11.6 + 4.2 * math.cos(a), 1 + 4.0 * math.sin(a), 0.1)], (1.0, 0.7, 0.2), BARK, 5, pattern=39, id=4)
    for x, z, r in ((-11.5, 18.2, 3.6), (-6.5, 20.0, 3.4), (5.0, 20.2, 2.8), (12.0, 19.8, 2.6)):
        b.clump((x, 1.2, z), r, GREENS[1 if x < 0 else 3], 22, 2.0, 0.55)
    for x in (-10.5, 9.2, 11.6):
        b.ivy((x, 0.2, 17.6), 6.5 if x > 0 else 4)
    for s in (-1, 1):
        b.rope((1.6 + s * 2.0, 0.4, 17.6), (3.4 + s * 2.0, -1.8, 6.2), 0, 0.14, k=1)
    b.box((3.4, -1.8, 5.9), (5.2, 1.9, 0.5), BOARD, pattern=3, bottom=True)
    monkey(b, (3.4, -1.7, 7.2), 0.15, 1.05)
    monkey(b, (-3.6, 0.0, 18.9), -0.2, 0.80, fur=(0.12, 0.09, 0.07))
    monkey(b, (8.3, 0.0, 12.6), 0.3, 0.86, hang=True, fur=(0.42, 0.24, 0.10))
    b.tufts(24, 14.5, 7, 2.6, ring=0.6)
    b.fern((9.0, 2.0, 0.2), 4.0, GREENS[2], 6)


def giants(b):
    """Flowers taller than a man, and a speckled red giant on the ground"""
    b.patch(14, 8.5, MOSSY, 0.5)
    for i in range(5):                                              # the red giant
        a = i * TAU / 5 + 0.3
        t, u = np.meshgrid(many(0.25, 1, 6), many(-1, 1, 5), indexing="ij")
        w = 2.9 * np.sin(math.pi * np.clip(t * 0.88, 0, 1)) ** 0.6 * u
        r, z = 7.0 * t, 1.6 + 1.5 * np.sin(t * 3.0) - 0.5 * u * u
        spots = np.sin(t * 17 + i) * np.sin(u * 6 + t * 5) > 0.45
        b.surface(np.stack([5.4 + r * math.cos(a) - w * math.sin(a), -1.4 + 0.72 * (r * math.sin(a) + w * math.cos(a)), z], 2), np.where(spots[..., None], (0.93, 0.70, 0.46), (0.62, 0.07, 0.03)), rough=0.6, shade=np.full(t.shape, 1.0))
    b.lathe((5.4, -1.4, 0.6), [(2.3, 0), (2.7, 1.4), (2.2, 2.5), (1.5, 2.2)], (0.78, 0.26, 0.08), 12)
    b.fan((5.4, -1.4, 2.5), (0, 0, 1), 1.7, (0.16, 0.03, 0.01), 10, pattern=0)
    for x, y, h, r, c, d, lean in ((-6.5, 1.5, 17.5, 4.6, (0.96, 0.56, 0.03), (0.22, 0.09, 0.03), 0.10), (-0.4, 3.2, 21.0, 4.0, (0.88, 0.84, 0.70), (0.95, 0.60, 0.05), -0.05), (-10.8, -1.2, 11.5, 3.3, (0.86, 0.16, 0.03), (0.95, 0.70, 0.10), 0.15)):
        top = np.array((x + lean * h, y - 1.4, h))
        b.tube([(x, y, 0), (x - lean * 6, y, h * 0.5), top + (0, 0.9, -0.5), top], (0.55, 0.42, 0.36, 0.4), GREENS[0], 6)
        for z in (0.30, 0.50):
            s = 1 if z > 0.4 else -1
            b.broad((x, y, h * z - 1.0), h * 0.20, GREENS[1], 3)
        with b.put(tuple(top), 0, 1, 1.05):
            for ring, (n, big, lift) in enumerate(((9, 1.0, 0.18), (7, 0.72, 0.45))):
                a = np.arange(n) * TAU / n + ring * 0.3
                D = np.stack([np.cos(a), np.sin(a), np.full(n, lift)], 1)
                b.leaves(np.tile((0, 0, 0.1 * ring), (n, 1)) + D * 0.5, D, -D * 0.4 + (0, 0, 1), r * big, r * 0.55 * big, np.asarray(c) * (1.0 - 0.18 * ring), 1.0, -0.05)
            b.ball((0, 0, 0.35), r * 0.36, d, 9, squash=0.55, pattern=3)
    b.fern((11.5, 3.5, 0.2), 4.6, GREENS[1], 7)
    b.tufts(26, 13.5, 8, 3.0, ring=0.6)


def columns(b):
    """Three broken columns with a beam, one lies in the grass"""
    b.patch(17, 9.5, MOSSY, 0.5)
    b.block((-4, 1.6, 0), (22, 8.6, 1.4), 0.02, DARK)
    b.block((-4, 1.8, 1.4), (20, 7.2, 1.1), 0.02, PALE)

    def column(x, y, h, whole):
        b.block((x, y, 2.5), (4.4, 4.4, 1.0), 0.05, STONE)
        m = max(int(h / 3.2), 1)
        for i in range(m):
            b.lathe((x + 0.12 * math.sin(i * 3), y, 3.5 + i * h / m), [(1.62, 0), (1.72, 0.25), (1.66, h / m - 0.3), (1.52, h / m)], np.asarray((STONE, PALE)[i % 2]) * b.rng.uniform(0.9, 1.1), 10, pattern=39, id=3)
        if whole:
            b.block((x, y, 3.5 + h), (4.6, 4.6, 0.9), 0, RED, bottom=True)
            b.block((x, y, 4.4 + h), (5.0, 5.0, 0.9), 0, PALE, bottom=True)
        else:
            b.lathe((x, y, 3.5 + h), [(1.5, 0), (0.9, 0.7), (0, 0.3)], PALE, 6, smooth=False, pattern=39, id=3)
    column(-11.0, 1.8, 12.8, True)
    column(-4.0, 1.8, 12.8, True)
    column(3.4, 1.8, 6.2, False)
    with b.put((-7.2, 1.8, 18.1), 0, 1, 0, 0.03):
        b.block((0, 0, 0), (13.0, 4.4, 2.6), 0, STONE, bottom=True)
        for k in range(6):
            b.block((-5.0 + 2.0 * k, -2.25, 0.6), (1.2, 0.4, 1.4), 0, (TEAL, OCHRE)[k % 2], bottom=True)
    for x, l in ((-12.2, 9), (-6.6, 6), (-1.8, 11)):
        b.ivy((x, -0.7, 19.6), l)
    b.clump((-8.6, 2.0, 21.2), 2.6, GREENS[1], 26, 1.4, 0.4)
    b.clump((-3.4, 2.0, 21.0), 1.9, GREENS[3], 20, 1.2, 0.45)
    for i, (x, y, a) in enumerate(((8.6, -3.8, 0.35), (12.4, -2.2, 0.45))):          # drums that fell
        d = np.array((math.cos(a), math.sin(a), 0)) * 1.7
        p = np.array((x, y, 2.0))
        b.bar(p - d, p + d, 1.75, (PALE, STONE)[i], 10, pattern=39, id=3, rough=0.9)
        for s in (-1, 1):
            b.fan(p + d * s, d * s, 1.75, PALE, 10)
    b.block((6.5, 3.4, 0.2), (3.4, 3.0, 2.2), 0.7, STONE)
    b.fern((12.5, 3.0, 0.2), 5.0, GREENS[1], 8)
    b.bush((-14.5, -2.5), 2.8)
    b.tufts(28, 16.5, 9, 2.8, ring=0.7)


def creek(b):
    """A small arched bridge over running water, with railings; somebody fishes"""
    t = many(0, 1, 15)
    x0 = 1.2 * np.sin(t * 6)
    u = many(-1, 1, 7)
    y = -11.5 + 23 * t
    b.patch(20, 11.8, MOSSY, 0, wild=0.08, up=(1.7, 1.7, 1.5, 0.9, -0.1))
    W = np.stack([x0[:, None] + 5.0 * u * (1 + 0.12 * np.sin(t * 9))[:, None], np.repeat(y[:, None], 7, 1), np.repeat((1.75 + 0.15 * np.minimum(1, 6 * np.minimum(t, 1 - t)))[:, None], 7, 1) - 0.4 * (np.abs(2 * t - 1) ** 8)[:, None]], 2)
    b.surface(W, (0.03, 0.15, 0.13), along=np.repeat((180 + 60 * t)[:, None], 7, 1), across=np.repeat(((u + 1) * 50)[None], 15, 0), rough=0.1, pattern=38, shade=np.full((15, 7), 0.95))
    for i in range(15):
        for s in (-1, 1):
            if (i + s) % 3 == 0 or i % 5 == 1:
                b.rock((x0[i] + s * 5.4, y[i] * 0.92, 1.6), b.rng.uniform(0.9, 1.7), n=5)
    arch = lambda q: np.array((q * 11.5, 0.0, 2.0 + 5.4 * (1 - q * q)))
    for q in many(-0.97, 0.97, 17):
        p, k = arch(q), math.atan2(-2 * q * 5.4, 11.5)
        with b.put(tuple(p), 0, 1, 0, -k):
            b.box((0, 0, -0.2), (1.25, 6.0, 0.4), np.asarray(BOARD) * b.rng.uniform(0.8, 1.3), pattern=3, bottom=True)
    for s in (-1, 1):
        b.tube([arch(q) + (0, s * 2.8, -0.35) for q in many(-1, 1, 9)], 0.40, (0.45, 0.08, 0.04), 5, pattern=3)
        b.tube([arch(q) + (0, s * 2.8, 3.4) for q in many(-1, 1, 9)], 0.30, (0.45, 0.08, 0.04), 5, pattern=3)
        for q in many(-1, 1, 7):
            b.bar(arch(q) + (0, s * 2.8, -0.4), arch(q) + (0, s * 2.8, 3.6 if abs(q) < 1 else 4.6), 0.30, (0.45, 0.08, 0.04), 5, pattern=3)
    b.person((3.0, -1.4, 7.2), 0.2, (0.88, 0.58, 0.08), (0.10, 0.17, 0.30), arms=((0.4, -0.9, 0.1), (-0.3, -0.9, 0.0)))
    b.bar((3.4, -2.8, 8.7), (4.6, -7.4, 11.0), 0.10, STRAW, 3)
    b.bar((4.6, -7.4, 11.0), (4.6, -7.6, 2.2), 0.04, (0.8, 0.8, 0.75), 3)
    b.fern((-14, 3.0, 1.5), 5.0, GREENS[1], 6)
    b.broad((14.5, 2.5, 1.5), 7.0, GREENS[3], 7)
    b.broad((-11.5, -5.0, 1.5), 3.6, GREENS[2], 6)
    for x, y_ in ((12, -5.5), (14, -4.0), (-15, -3)):
        b.flower((x, y_, 1.2), 2.6, 1.3, (0.90, 0.30, 0.04))
    b.tufts(24, 19, 11, 2.8, ring=0.75, z=0.5)


def drums(b):
    """A round place with a fire, drums and two players"""
    b.patch(14, 9.5, EARTH, 0.4, kind=33)
    b.fire((0, -1.8, 0.4), 1.9)
    for x, y, r, h, c in ((-6.6, 1.5, 2.2, 5.6, RED), (-10.0, -2.2, 1.6, 3.8, TEAL), (7.0, 1.6, 2.6, 4.4, OCHRE)):
        b.lathe((x, y, 0.4), [(r * 0.80, 0), (r * 0.66, h * 0.35), (r, h * 0.92), (r * 1.02, h)], np.asarray(c), 12, pattern=3)
        b.fan((x, y, 0.4 + h), (0, 0, 1), r, (0.88, 0.80, 0.62), 12, pattern=4)
        for z in (0.12, 0.90):
            q = r * (0.79 if z < 0.5 else 1.02)
            b.lathe((x, y, 0.4 + h * z), [(q, 0), (q, h * 0.07)], ROPE, 12, pattern=3)
        for i in range(8):
            a, a2 = i * TAU / 8, (i + 0.5) * TAU / 8
            b.bar((x + r * 1.02 * math.cos(a), y + r * 1.02 * math.sin(a), 0.4 + h * 0.92), (x + r * 0.76 * math.cos(a2), y + r * 0.76 * math.sin(a2), 0.4 + h * 0.35), 0.08, ROPE, 3)
    b.person((-6.6, 4.8, 0.3), 0.0, (0.84, 0.50, 0.08), hat=None, skin=2, h=8.0, arms=((0.2, -0.8, 0.5), (-0.2, -0.9, -0.3)))
    b.person((7.0, 5.2, 0.3), -0.1, (0.60, 0.10, 0.05), hat=None, skin=0, h=7.4, arms=((0.2, -0.9, -0.2), (-0.3, -0.8, 0.8)))
    b.bar((3.6, -6.8, 1.3), (11.5, -4.6, 1.3), 1.1, BARK, 8, pattern=39, id=4)
    for p, d in (((3.6, -6.8, 1.3), (-1, -0.28, 0)), ((11.5, -4.6, 1.3), (1, 0.28, 0))):
        b.fan(p, d, 1.1, (0.55, 0.38, 0.18), 8, pattern=3)
    for s in (-1, 1):                                               # torches
        b.bar((s * 12.2, 3.4, 0), (s * 12.2, 3.4, 9.0), 0.32, BAMBOO, 5, pattern=3)
        b.lathe((s * 12.2, 3.4, 8.6), [(0.4, 0), (0.9, 1.0)], IRON, 7)
        b.lathe((s * 12.2, 3.4, 9.4), [(0.65, 0), (0.75, 0.6), (0.3, 1.8), (0, 2.6)], (2.4, 0.85, 0.09), 6, pattern=255)
    b.tufts(20, 13.6, 9, 2.6, ring=0.85)


def stall(b):
    """Fruit for sale below a striped cloth"""
    b.patch(11.5, 8, EARTH, 0.35, kind=33)
    for x in (-7, 7):
        for y, h in ((-3.0, 11.5), (3.5, 14.5)):
            b.wood((x, y, 0), (x, y, h), 0.36, BAMBOO)
    n = 10
    for i in range(n):                                              # the cloth, sagging, with a scalloped edge
        a, c = many(-8.6, 8.6, n + 1)[i:i + 2], ((0.86, 0.80, 0.64), (0.06, 0.36, 0.34))[i % 2]
        t = many(0, 1, 5)
        V = np.stack([np.stack([np.full(5, x), -4.8 + 9.6 * t, 10.9 + 3.9 * t - 1.6 * t * (1 - t)], 1) for x in a], 0)
        b.surface(V, c, pattern=4, rough=0.9, shade=np.full((2, 5), 1.0))
        b.quad([(a[0], -4.8, 10.9), (a[1], -4.8, 10.9), (a[1] - 0.35, -4.95, 9.4), (a[0] + 0.35, -4.95, 9.4)], c, pattern=4)
    b.box((0, -1.6, 0), (14.4, 4.6, 3.4), BOARD, pattern=3)
    b.box((0, -1.6, 3.4), (15.2, 5.4, 0.4), np.asarray(BOARD) * 1.3, pattern=3, bottom=True)
    g = b.rng
    for x, c, r in ((-5.4, (0.90, 0.42, 0.03), 0.62), (-1.8, (0.72, 0.06, 0.03), 0.58), (1.8, (0.36, 0.48, 0.04), 0.72), (5.4, (0.94, 0.66, 0.06), 0.56)):
        with b.put((x, -2.2, 3.9), 0, 1, 0.30):
            b.box((0, 0, 0), (3.1, 3.0, 0.7), STRAW, pattern=3)
            for i in range(9):
                b.ball(((i % 3 - 1) * 0.92, (i // 3 - 1) * 0.9, 0.95 + 0.1 * (i % 2)), r, np.asarray(c) * g.uniform(0.85, 1.1), 5, rough=0.4)
    b.person((0.8, 2.6, 0.2), 0.0, (0.70, 0.12, 0.05), h=6.0, arms=((0.6, -0.5, 0.8), (-0.5, -0.4, -0.7)))
    b.tube([(-6.9, -3.3, 10.8), (-6.9, -3.4, 9.6)], 0.1, ROPE, 3)
    for i in range(7):
        a = i * 0.9
        b.tube([(-6.9, -3.4, 9.6), (-6.9 + 0.8 * math.cos(a), -3.4 + 0.8 * math.sin(a), 8.6), (-6.9 + 0.75 * math.cos(a), -3.4 + 0.75 * math.sin(a), 7.2)], (0.2, 0.36, 0.08), (0.90, 0.64, 0.06), 4)
    b.lathe((9.0, -3.8, 0.2), [(1.3, 0), (1.8, 1.4), (1.6, 2.2)], STRAW, 9, pattern=3)
    b.bush((9.0, -3.8, 1.4), 1.6, GREENS[3], 14)
    b.tufts(16, 11, 7.6, 2.4, ring=0.85)


def spring(b):
    """A wall with a carved face; water runs from its mouth into a basin"""
    b.patch(12, 9.5, MOSSY, 0.4)
    b.block((0, 4.6, 0), (15, 3.4, 9.5), 0, STONE)
    b.block((0, 4.5, 9.5), (16, 4.2, 1.4), 0, PALE, bottom=True)
    b.block((0, 4.6, 10.9), (9.4, 3.2, 3.0), 0, STONE)
    b.block((0, 4.5, 13.9), (10.4, 4.0, 1.1), 0, RED, bottom=True)
    b.lathe((0, 4.5, 15.0), [(1.6, 0), (2.2, 0.8), (1.0, 1.8), (0, 3.2)], OCHRE, 8, pattern=39, id=3)
    for s in (-1, 1):
        b.block((s * 7.0, 3.6, 0), (3.0, 3.4, 11.8), 0, PALE)
        b.lathe((s * 7.0, 3.6, 11.8), [(0.8, 0), (1.7, 0.8), (1.6, 1.4), (1.2, 1.4)], CLAY, 8, pattern=3)
        b.bush((s * 7.0, 3.6, 12.8), 1.9, GREENS[1 if s > 0 else 3], 20)
        b.bar((s * 1.7, 2.9, 10.6), (s * 1.7, 2.4, 10.6), 1.0, TEAL, 9, pattern=39, id=3)
        b.fan((s * 1.7, 2.39, 10.6), (0, -1, 0), 1.0, PALE, 9)
        b.fan((s * 1.7, 2.35, 10.5), (0, -1, 0), 0.45, (0.03, 0.03, 0.03), 7, pattern=0)
    b.box((0, 2.3, 8.6), (1.7, 1.8, 2.6), OCHRE, taper=0.55, pattern=39, id=3, bottom=True)
    b.box((0, 2.75, 5.6), (4.6, 0.9, 2.7), (0.03, 0.03, 0.03), bottom=True)
    b.block((0, 2.3, 8.0), (5.6, 1.6, 0.8), 0, PALE, bottom=True)
    b.block((0, 2.0, 4.8), (4.8, 2.4, 0.9), 0, PALE, bottom=True)
    t, u = np.meshgrid(many(0, 1, 8), many(-1, 1, 5), indexing="ij")
    b.surface(np.stack([1.7 * u * (1 - 0.1 * t), 0.9 - 2.0 * t ** 0.6, 5.9 - 3.6 * t ** 1.8], 2), (0.30, 0.42, 0.42), out=(0, 9, 3), along=t * 160 + 30, across=110 + (u + 1) * 50, pattern=38, rough=0.35, shade=np.full(t.shape, 1.0))
    b.lathe((0, -1.6, 0.2), [(6.6, 0), (6.9, 0.6), (6.9, 2.4), (6.0, 2.6), (5.9, 1.6)], STONE, 18, smooth=False, squash=0.72, pattern=39, id=3)
    a, q = np.meshgrid(many(0, TAU, 19), many(0, 1, 4), indexing="ij")
    b.surface(np.stack([5.95 * q * np.cos(a), -1.6 + 4.28 * q * np.sin(a), np.full(a.shape, 2.35)], 2), (0.03, 0.15, 0.13), along=190 + 6 * q * np.cos(a), across=50 + 12 * q * np.sin(a), pattern=38, rough=0.1, shade=np.full(a.shape, 1.0))
    b.ivy((-5.2, 2.1, 10.6), 6)
    b.ivy((5.0, 2.1, 10.6), 4.5)
    b.lathe((7.8, -4.4, 0.2), [(0.9, 0), (1.4, 1.1), (0.7, 2.4), (0.95, 2.9)], CLAY, 9, pattern=3)
    b.fern((-8.6, -3.8, 0.2), 3.6, GREENS[1], 7)
    b.tufts(18, 11.5, 9, 2.4, ring=0.8)


def hammock(b):
    """Somebody rests between two palms, his hat over the face"""
    b.patch(17, 8, LAWN, 0.4, kind=21)
    b.small_palm((-11.5, 1, 0), 24, 10.2, GREENS[1], (-1.6, 0), 9, True)
    b.small_palm((11.0, 1, 0), 20.5, 9.4, GREENS[3], (2.2, 0), 8)
    t, u = np.meshgrid(many(0, 1, 15), many(-1, 1, 6), indexing="ij")
    w = 2.6 * np.sin(math.pi * np.clip(0.05 + 0.9 * t, 0, 1)) ** 0.7
    X, Z = -8.6 + 16.8 * t, 9.0 - 16.0 * t * (1 - t)
    c = np.where((np.arange(15) % 3 == 0)[:, None, None], (0.90, 0.80, 0.56), np.where((np.arange(15) % 3 == 1)[:, None, None], (0.72, 0.13, 0.05), (0.06, 0.32, 0.36)))
    b.surface(np.stack([X, 1 + w * u, Z + 1.3 * u * u * (w / 2.6)], 2), np.broadcast_to(c, (15, 6, 3)), pattern=4, rough=0.9, shade=np.full(t.shape, 0.95))
    for x, p in ((-8.6, (-11.7, 1, 11.0)), (8.2, (11.2, 1, 11.0))):
        for s in (-1, 0, 1):
            b.bar((x, 1 + s * 1.0, 9.0), p, 0.10, ROPE, 3)
    b.tube([(-3.6, 1, 6.4), (-1.5, 1, 5.9), (1.5, 1, 5.8), (4.5, 0.8, 6.7)], (0.75, 0.85, 0.6, 0.35), [(0.86, 0.78, 0.60)] * 2 + [(0.16, 0.20, 0.30)] * 2, 7)
    b.ball((-4.6, 1, 7.1), 0.62, SKIN[0], 8)
    with b.put((-4.4, 0.9, 7.5), 0, 1, 0, 0.35):
        b.lathe((0, 0, 0), [(1.35, 0), (0.72, 0.15), (0.6, 0.8), (0, 0.9)], STRAW, 9)
    b.box((-2.5, -4.4, 0.2), (4.2, 2.6, 2.0), BOARD, 0.15, pattern=3)            # a table with a coconut and a book
    b.ball((-3.3, -4.4, 2.8), 0.75, (0.40, 0.24, 0.09), 7)
    b.box((-1.5, -4.6, 2.2), (1.3, 0.9, 0.3), (0.10, 0.24, 0.40), 0.5)
    b.flower((6.5, -3.5, 0.2), 2.6, 1.3, (0.90, 0.62, 0.06))
    b.flower((8.2, -4.2, 0.2), 2.0, 1.1, (0.88, 0.22, 0.04))
    b.tufts(26, 16.5, 7.6, 2.6, ring=0.75)


def parrots(b):
    """A bare grey tree full of parrots"""
    b.patch(9, 7, MOSSY, 0.5)
    G = (0.44, 0.38, 0.30)
    b.tube([(0, 0, 0), (0.4, 0, 5), (-0.6, 0, 11), (0.6, 0, 17), (0.2, 0, 21)], (1.8, 1.05, 0.85, 0.55, 0.2), G, 8, pattern=39, id=4)
    ends = [((0, 0, 7), (4.5, -1.0, 9.5), (8.0, -1.5, 13.2)), ((-0.5, 0, 9.5), (-4.4, -0.6, 11.6), (-7.6, -1.0, 11.4)), ((0.2, 0, 14), (-3.0, 0.4, 17.0), (-4.6, 0.5, 20.0)), ((0.5, 0, 15), (3.4, 0.2, 17.4), (6.0, 0, 18.2))]
    for q in ends:
        b.tube(q, (0.62, 0.42, 0.14), G, 6, pattern=39, id=4)
    for p, a, k in (((4.4, -1.0, 11.2), -1.2, 0), ((-4.6, -0.7, 13.2), -1.9, 1), ((3.6, 0.2, 19.0), -2.2, 3)):
        b.parrot(p, a, 5.6, FEATHERS[k])
    for i in range(5):
        a = i * TAU / 5
        b.tube([(0, 0, 1.6), (2.2 * math.cos(a), 2.2 * math.sin(a), 0.8), (4.4 * math.cos(a), 4.4 * math.sin(a), 0.1)], (0.9, 0.55, 0.12), G, 5, pattern=39, id=4)
    b.fern((-4.8, 2.0, 0.2), 4.0, GREENS[1], 7)
    b.broad((4.8, 1.8, 0.2), 5.0, GREENS[3], 6)
    b.tufts(16, 8.6, 6.6, 2.4, ring=0.7)


def tortoise(b):
    """A very old giant tortoise; a little garden grows on its back"""
    b.patch(13, 8.5, LAWN, 0.4, kind=21)
    S = (0.40, 0.42, 0.22)
    with b.put((0.6, 0.6, 0.3), -0.95):
        b.lathe((0, 0, 2.2), [(6.0, 0), (6.4, 0.7), (6.0, 2.2), (4.6, 4.6), (2.4, 6.0), (0, 6.4)], (0.30, 0.20, 0.09), 14, squash=1.28, pattern=3)
        for ring, (n, r, z, s) in enumerate(((1, 0, 8.45, 1.9), (6, 3.6, 7.2, 1.55), (10, 5.65, 4.7, 1.45))):              # the plates of the shell
            for i in range(n):
                a = i * TAU / n + ring * 0.3
                tilt = (0, 0.62, 1.12)[ring]
                with b.put((r * math.cos(a), 1.28 * r * math.sin(a), z), a, 1, 0, tilt):
                    b.lathe((0, 0, 0), [(s, -0.15), (s * 0.72, 0.42), (0, 0.55)], ((0.58, 0.40, 0.14), (0.46, 0.33, 0.12))[(i + ring) % 2], 6, smooth=False, pattern=3)
        b.tube([(0, -6.8, 3.0), (0, -9.0, 4.1), (0, -10.4, 5.6), (0, -11.8, 6.0), (0, -12.7, 5.6)], (1.9, 1.35, 1.35, 1.45, 0.5), S, 8, pattern=3)
        for s in (-1, 1):
            b.ball((s * 1.12, -11.7, 6.5), 0.40, (0.02, 0.02, 0.02), 6, rough=0.1, coat=1.0)
            for y in (-5.2, 5.0):
                b.tube([(s * 4.0, y * 0.8, 3.2), (s * 5.4, y, 1.8), (s * 5.6, y * 1.04, 0.0)], (1.7, 1.5, 1.6), S, 7, pattern=3)
        b.tube([(0, 7.6, 2.6), (0, 9.2, 1.6)], (0.7, 0.15), S, 5)
    b.clump((0.6, 1.4, 9.2), 2.2, GREENS[3], 20, 1.3, 0.5)
    b.flower((2.6, 0.2, 8.4), 2.6, 1.2, (0.90, 0.24, 0.03))
    b.flower((-0.8, 0.0, 8.6), 2.0, 1.0, (0.94, 0.80, 0.50))
    b.tree((1.6, 2.4, 8.2), 7.5, 3.0, GREENS[1], 3, (0.6, 0), 0.6, 18)
    b.tufts(26, 12.6, 8.0, 2.8, ring=0.7)


def elephant(b):
    """A young elephant that splashes in a puddle"""
    C, pink = (0.27, 0.27, 0.28), (0.50, 0.34, 0.27)
    b.patch(13.5, 8.5, (0.30, 0.22, 0.12), 0.4, kind=33)
    a, q = np.meshgrid(many(0, TAU, 17), many(0, 1, 4), indexing="ij")
    b.surface(np.stack([-6.5 + 5.2 * q * np.cos(a), -3.0 + 3.2 * q * np.sin(a), np.full(a.shape, 0.55)], 2), (0.03, 0.15, 0.13), along=230 + 5 * q * np.cos(a), across=50 + 10 * q * np.sin(a), pattern=38, rough=0.1, shade=np.full(a.shape, 1.0))
    with b.put((1.5, 0.6, 0.3), -1.0, 1.0):
        b.tube([(0, 6.0, 7.0), (0, 5.0, 7.6), (0, 2.5, 8.4), (0, -0.8, 8.4), (0, -3.0, 8.4), (0, -4.0, 8.4)], (0.4, 3.0, 4.1, 3.9, 2.9, 0.5), C, 12, pattern=3)
        for s in (-1, 1):
            for y in (-1.6, 3.4):
                b.tube([(s * 2.1, y, 7.0), (s * 2.2, y - 0.1, 3.0), (s * 2.2, y - 0.1, 0.0)], (1.7, 1.25, 1.45), C, 8, pattern=3)
                for k in (-1, 0, 1):
                    b.ball((s * 2.2 + k * 0.7, y - 1.35, 0.35), 0.35, (0.62, 0.55, 0.45), 5)
            t = many(0, 1, 9)                                       # ears
            e = np.stack([s * (2.3 + 4.0 * np.sin(math.pi * t) ** 0.7), -4.2 + 1.6 * np.sin(math.pi * t), 14.0 - 6.6 * t + 1.2 * np.sin(math.pi * t)], 1)
            i0 = np.stack([np.full(9, s * 2.0), np.full(9, -4.6), 13.2 - 4.6 * t], 1)
            b.surface(np.stack([i0, (i0 + e) / 2 - (0, 0.7, 0), e], 1), np.stack([np.full((9, 3), C), np.full((9, 3), pink), np.full((9, 3), C)], 1), pattern=3, shade=np.full((9, 3), 0.95))
            b.ball((s * 1.9, -7.0, 12.0), 0.40, (0.02, 0.015, 0.01), 6, rough=0.1, coat=1.0)
            b.tube([(s * 1.3, -7.4, 9.6), (s * 1.6, -9.2, 9.0), (s * 1.6, -10.2, 9.6)], (0.45, 0.35, 0.08), (0.88, 0.83, 0.68), 6)
        b.ball((0, -4.9, 11.4), 3.2, C, 12, pattern=3)
        b.tube([(0, -7.4, 11.0), (0, -8.8, 9.4), (0, -10.0, 8.6), (0, -11.4, 9.6), (0, -11.8, 12.0), (0, -11.2, 14.0)], (1.5, 1.15, 0.95, 0.80, 0.70, 0.75), C, 8, pattern=3)
        b.tube([(0, 6.2, 8.0), (0, 7.2, 6.0), (0, 7.2, 3.8)], (0.35, 0.2, 0.3), C, 5)
        for i in range(12):                                         # drops
            u = i / 11
            b.ball((0.7 * math.sin(i * 2.4), -11.2 + 4.0 * u, 15.0 + 7.0 * u * (1 - u) * 1.7 + 0.5 * math.cos(i * 1.7)), 0.30, (0.55, 0.72, 0.78), 4, rough=0.1)
    b.fern((9.5, 4.0, 0.2), 4.4, GREENS[1], 7)
    b.tufts(24, 13, 8, 3.0, ring=0.8)


def signpost(b):
    """Arrows to all sides (signs, no words), a rucksack and a lantern"""
    b.patch(9, 7.0, LAWN, 0.4, kind=21)
    b.wood((0, 0, 0), (0.3, 0, 19.5), 0.60, BARK, 7)
    for i, (z, s, c, a) in enumerate(((16.0, 1, (0.84, 0.60, 0.20), 0.05), (12.8, -1, (0.06, 0.34, 0.33), -0.08), (9.6, 1, (0.58, 0.12, 0.05), -0.04))):
        with b.put((0.2, -0.75, z), 0, 1, 0, a):
            V = np.array([(-2.4 * s, 0, 0), (6.4 * s, 0, 0), (8.2 * s, 0, 1.2), (6.4 * s, 0, 2.4), (-2.4 * s, 0, 2.4)])
            for y, n in ((-0.25, -1), (0.25, 1)):
                b.add(V + (0, y, 0), np.tile((0, n, 0), (5, 1)), [(0, 1, 2), (0, 2, 3), (0, 3, 4)], c, pattern=3)
            for p, q in zip(V, np.roll(V, -1, 0)):
                b.quad([p + (0, -0.25, 0), q + (0, -0.25, 0), q + (0, 0.25, 0), p + (0, 0.25, 0)], np.asarray(c) * 0.6, pattern=3)
            W, x = (0.92, 0.86, 0.68), 1.9 * s                      # what is there: a temple, water, a tent
            if i == 0:
                for k in range(3):
                    b.box((x, -0.3, 0.35 + 0.55 * k), (2.6 - 0.8 * k, 0.15, 0.5), W, bottom=True)
            elif i == 1:
                for k in range(2):
                    b.tube([(x - 1.5 + 0.5 * m, -0.32, 0.8 + 0.8 * k + 0.22 * math.sin(m * 1.6)) for m in range(7)], 0.14, W, 3)
            else:
                b.add([(x - 1.4, -0.32, 0.4), (x + 1.4, -0.32, 0.4), (x, -0.32, 2.1)], np.tile((0, -1, 0), (3, 1)), [(0, 1, 2)], W)
    b.lamp((-4.6, -2.9, 0.3), 1.0)
    b.lathe((3.6, -2.0, 0.3), [(1.7, 0), (2.0, 1.2), (1.8, 3.4), (0.8, 4.4)], (0.62, 0.24, 0.05), 9, squash=0.75, pattern=4)
    b.bar((1.9, -2.0, 5.0), (5.3, -2.0, 5.0), 0.8, (0.20, 0.30, 0.16), 7, pattern=4)
    b.box((3.6, -3.5, 0.8), (2.0, 0.6, 1.5), (0.48, 0.17, 0.04), pattern=4)
    b.rock((-2.6, 1.6, 0.6), 2.0, n=7)
    b.fern((-5.6, 1.6, 0.2), 4.2, GREENS[1], 7)
    b.ivy((-0.5, -0.65, 9.2), 8)
    b.tufts(20, 8.6, 6.6, 2.6, ring=0.6)


# ---- row 2: ruins, huts, ponds
def hut(b, at, r, h, roof, wall=STRAW, door=0.0, color=THATCH, n=10):
    """A round hut of canes with a door, a window and a roof of leaves"""
    x, y, z = at
    with b.put(at, door):
        b.lathe((0, 0, 0), [(r, 0), (r * 1.02, h)], wall, n * 2, smooth=False, pattern=33, id=3, rough=0.9)
        for i in range(n):
            a = (i + 0.5) * TAU / n
            b.bar((r * 1.02 * math.cos(a), r * 1.02 * math.sin(a), 0), (r * 1.03 * math.cos(a), r * 1.03 * math.sin(a), h), 0.25, BARK, 4, pattern=3)
        b.box((0, -r * 0.98, 0), (3.0, 0.9, h * 0.80), (0.025, 0.018, 0.012))
        for s in (-1, 1):
            b.bar((s * 1.6, -r * 1.06, 0), (s * 1.6, -r * 1.06, h * 0.84), 0.28, BOARD, 5, pattern=3)
        b.bar((-2.0, -r * 1.06, h * 0.84), (2.0, -r * 1.06, h * 0.84), 0.30, BOARD, 5, pattern=3)
        b.lathe((0, 0, h * 0.42), [(r * 1.05, 0), (r * 1.05, 0.6)], ROPE, n, pattern=3)
        b.thatch((0, 0, h - 0.6), r * 1.45, roof, color, n + 2)


def rail(b, way, h=2.2, r=0.16, color=ROPE, every=1):
    for i, p in enumerate(way):
        if i % every == 0:
            b.wood(p, np.asarray(p) + (0, 0, h), 0.22, BARK, 4)
    for z in (0.55, 1.0):
        b.tube(np.asarray(way, float) + (0, 0, h * z), r, color, 3, rough=0.9)


def temple(b):
    """A stepped temple with wide stairs, a red roof with a comb, fire bowls"""
    b.patch(45, 19.5, MOSSY, 0.4, n=34, wild=0.06)
    g, h, tiers = b.rng, 6.6, 4
    for i in range(tiers):
        w, d, z = 74 - 14.5 * i, 31 - 5.2 * i, i * h
        b.block((0, 2.6, z), (w, d, h * 0.72), 0, (STONE, PALE)[i % 2], taper=0.975)
        b.block((0, 2.6, z + h * 0.72), (w * 1.012, d * 1.02, h * 0.28), 0, (PALE, STONE)[i % 2], bottom=True)
        front, m = 2.6 - d / 2, int((w - 20) / 2 / 5.2)
        for s in (-1, 1):
            for k in range(m):                                      # sunken fields with carved signs
                x = s * (11.5 + 5.2 * k)
                b.box((x, front - 0.02, z + 1.0), (3.4, 0.5, 2.9), (0.10, 0.09, 0.06), bottom=True)
                b.box((x, front - 0.16, z + 1.5), (1.7, 0.5, 1.7), (RED, OCHRE, TEAL)[(k + i) % 3], 0, bottom=True, pattern=39, id=3)
            for _ in range(2):
                x = s * g.uniform(11, max(w / 2 - 3, 12))
                if g.random() < 0.65:
                    b.clump((x, front + 1.2, z + h + 0.6), g.uniform(1.5, 2.6), GREENS[g.integers(5)], 13, 1.7, 0.6)
                else:
                    b.ivy((x, front - 0.75, z + h), g.uniform(3, 6), size=1.7)
    n = 16
    y0, y1 = -17.6, 2.6 - (31 - 5.2 * 3) / 2 + 0.5
    for k in range(n):                                              # the stairs
        y = y0 + (y1 - y0) * k / n
        b.block((0, (y + y1 + 1) / 2, tiers * h * k / n), (12.5, y1 + 1 - y, tiers * h / n + 0.05), 0, PALE)
    for s in (-1, 1):
        q = np.array([(y0 - 0.6, 0), (y0 - 0.6, 2.6), (y1, tiers * h + 1.6), (y1, 0)])
        for x in (s * 6.3, s * 8.5):
            b.add([(x, *p) for p in q], np.tile((s if abs(x) > 7 else -s, 0, 0), (4, 1)), [(0, 1, 2), (0, 2, 3)], STONE, pattern=39, id=3)
        b.quad([(s * 6.3, *q[1]), (s * 8.5, *q[1]), (s * 8.5, *q[2]), (s * 6.3, *q[2])], RED, pattern=39, id=3)
        b.quad([(s * 6.3, *q[0]), (s * 8.5, *q[0]), (s * 8.5, *q[1]), (s * 6.3, *q[1])], PALE, pattern=39, id=3)
        b.block((s * 12.6, -16.4, 0), (4.6, 4.6, 5.4), 0, PALE)     # fire bowls
        b.block((s * 12.6, -16.4, 5.4), (5.4, 5.4, 0.8), 0, TEAL, bottom=True)
        b.lathe((s * 12.6, -16.4, 6.2), [(0.8, 0), (2.2, 1.0), (2.4, 1.8), (1.9, 1.7)], IRON, 10)
        b.lathe((s * 12.6, -16.4, 7.6), [(1.7, 0), (1.5, 1.0), (0.6, 3.0), (0, 4.6)], (2.4, 0.80, 0.08), 7, pattern=255)
    z = tiers * h
    b.block((0, 3.0, z), (24, 10.5, 1.2), 0, PALE)
    b.block((0, 3.4, z + 1.2), (21, 8.4, 8.6), 0, PALE, taper=0.97)
    for x in (-6.4, 0, 6.4):
        b.box((x, -0.75, z + 1.2), (3.2, 0.5, 6.4), (0.02, 0.016, 0.012))
        b.block((x, -0.95, z + 7.5), (4.4, 0.8, 0.9), 0, OCHRE, bottom=True)
    for x in (-9.4, -3.2, 3.2, 9.4):
        b.block((x, -0.95, z + 1.2), (1.2, 0.9, 7.2), 0, TEAL)
    b.block((0, 3.2, z + 9.8), (23.5, 10.8, 1.3), 0, RED, bottom=True)
    b.block((0, 3.4, z + 11.1), (20.5, 8.6, 3.8), 0, STONE, taper=0.86)
    b.head((0, -0.4, z + 10.9), FRONT, 5.6, 0.16)
    for k in range(7):
        b.block(((k - 3) * 2.5, 4.0, z + 14.8), (2.0, 1.8, 8.4 - 1.25 * abs(k - 3)), 0, (OCHRE, PALE, RED, TEAL)[abs(k - 3)])
    b.clump((-9.5, 2.0, z + 12.0), 2.6, GREENS[1], 22, 1.6, 0.6)
    b.clump((8.6, 3.0, z + 14.6), 2.2, GREENS[3], 20, 1.4, 0.6)
    b.small_palm((-36, 9, 0), 30, 10, GREENS[1], (-3, 0), 8)
    b.tree((37, 7, 0), 25, 8.5, GREENS[0], 5, (2, 0), 0.55, 22)
    b.broad((-34, -8, 0.2), 8, GREENS[3], 7)
    b.fern((33, -9, 0.2), 6.5, GREENS[1], 8)
    b.person((2.5, -20.0 + 1.6, 0.4), 2.7, (0.86, 0.80, 0.62), arms=((0.7, -0.2, 0.7), (-0.5, 0, -0.9)))
    b.tufts(36, 43, 18.5, 3.0, ring=0.8)


def tree_houses(b):
    """Two old trees with huts in them, a hanging bridge between, ladders"""
    b.patch(43, 17, MOSSY, 0.5, n=24, wild=0.10)
    tops = []
    for x, h, r, c in ((-23, 42, 3.6, GREENS[0]), (22, 34, 3.2, GREENS[3])):
        mid = lambda q, x=x, h=h: np.array((x + 0.8 * (q / h) ** 1.6, 3 + 0.5 * (q / h) ** 1.6, q))
        b.tube([mid(q * h) for q in (0.0, 0.05, 0.14, 0.40, 0.75, 1.0)], r * np.array((1.7, 1.25, 1.05, 0.92, 0.78, 0.55)), (0.26, 0.19, 0.12), 10, pattern=39, id=4)
        for i in range(6):
            a = i * TAU / 6 + x
            b.tube([mid(6.5) + (r * 0.5 * math.cos(a), r * 0.5 * math.sin(a), 0), mid(2.6) + (r * 1.5 * math.cos(a), r * 1.5 * math.sin(a), 0), mid(0) + (r * 2.9 * math.cos(a), r * 2.5 * math.sin(a), 0)], (1.5, 1.2, 0.3), (0.26, 0.19, 0.12), 5, pattern=39, id=4)
        tops.append((x, h))
        for i in range(5):
            a, q = i * 2.4 + x, math.sqrt((i + 0.4) / 5)
            s = 6.0 + (i % 3) * 0.9
            p = np.array((x + 12.5 * q * math.cos(a), 3 + 9.5 * q * math.sin(a), h + 5.5 - 4.5 * q * q))
            b.tube([mid(h * 0.78), (mid(h * 0.9) + p) / 2, p], (1.3, 0.8, 0.4), BARK, 5, pattern=39, id=4)
            b.clump(p, s, np.asarray(c) * b.rng.uniform(0.9, 1.3), 22, 3.4, 0.5)
    decks = ((-23, 18.0, 9.2), (22, 13.0, 8.6))
    for (x, z, r), roof, col, wall in zip(decks, (10.5, 9.0), (THATCH, (0.42, 0.24, 0.10)), (STRAW, (0.58, 0.40, 0.18))):
        b.lathe((x, 3, z - 0.9), [(r, 0), (r, 0.9), (0, 0.901)], BOARD, 14, smooth=False, pattern=3)
        b.lathe((x, 3, z - 0.9), [(r, 0), (0, 0.0)], np.asarray(BOARD) * 0.5, 14, pattern=3)
        for i in range(6):
            a = i * TAU / 6
            b.wood((x + 3.0 * math.cos(a), 3 + 3.0 * math.sin(a), z - 7), (x + r * 0.85 * math.cos(a), 3 + r * 0.85 * math.sin(a), z - 0.7), 0.42, BARK)
        hut(b, (x, 3.8, z), 5.6, 7.0, roof, wall, 0.12 * np.sign(-x), col, 7)
        way = [(x + r * 0.95 * math.cos(a), 3 + r * 0.95 * math.sin(a), z) for a in (np.linspace(-2.75, -0.45, 7) if x < 0 else np.linspace(-2.65, -0.35, 7))]
        rail(b, way, 2.6)
        b.lamp((x + (5.2 if x < 0 else -5.2), -4.2, z + 0.1), 0.75)
    A, B = np.array((-14.0, 1.5, 18.0)), np.array((13.6, 1.5, 13.0))
    way = [A + (B - A) * t - np.array((0, 0, 9.0)) * t * (1 - t) for t in many(0, 1, 13)]
    for p, q in zip(way, way[1:]):
        for t in (0.25, 0.75):
            m = p + (q - p) * t
            b.box(m - (0, 0, 0.2), (1.45, 3.6, 0.35), np.asarray(BOARD) * b.rng.uniform(0.8, 1.4), pattern=3)
    for s in (-1, 1):
        W = np.array(way) + (0, s * 1.8, 0)
        b.tube(W, 0.18, ROPE, 3)
        b.tube(W + (0, 0, 2.7), 0.20, ROPE, 3)
        for p in W[::1]:
            b.bar(p, p + (0, 0, 2.7), 0.09, ROPE, 3)
    b.person((-2.5, 1.5, 13.6), 1.2, (0.86, 0.52, 0.06), arms=((0.8, 0.0, 0.4), (-0.8, 0, 0.4)))
    b.ladder((-19.5, -8.4, 0), (-20.8, -6.4, 18.2), 2.6)
    b.ladder((26.0, -8.0, 0), (25.4, -5.8, 13.2), 2.6)
    b.rope((14.6, -2.0, 12.4), (14.6, -2.2, 5.0), 0, 0.14, k=1)     # a basket on a rope
    b.lathe((14.6, -2.2, 2.6), [(1.2, 0), (1.8, 1.2), (1.7, 2.4)], STRAW, 9, pattern=3)
    b.boxed((3.5, -7.5, 0.4), 3.2, turn=0.2)
    b.boxed((-0.4, -6.4, 0.4), 2.4, turn=-0.3, color=(0.50, 0.34, 0.16))
    b.broad((-35, -3, 0.3), 8, GREENS[1], 7)
    b.fern((36, -4, 0.3), 7, GREENS[2], 8)
    b.tufts(32, 42, 16.5, 3.2, ring=0.5)


def root_gate(b):
    """A gate of old blocks; a strangler fig sits on it and lets its roots run down"""
    b.patch(31, 17, MOSSY, 0.5, n=28)
    g = b.rng
    for i in range(6):                                              # the way through it
        b.lathe((0.8 * math.sin(i * 2), -13.4 + 5.0 * i, 0.3), [(3.5, 0), (3.2, 0.55), (0, 0.75)], (0.50, 0.45, 0.34), 9, pattern=39, id=3)
    for s in (-1, 1):
        for k in range(5):
            b.block((s * 12.5 + g.uniform(-0.4, 0.4), 2, k * 5.0), (9.6 - 0.3 * k, 9.2 - 0.2 * k, 5.0), g.uniform(-0.04, 0.04), (STONE, PALE)[k % 2])
        b.block((s * 12.5, -2.9, 5.6), (5.4, 1.2, 9.5), 0, DARK, bottom=True)
        with b.put((s * 12.5, -3.3, 6.0)):
            b.head((0, 0, 0), FRONT, 8.6, 0.17)
        b.block((s * 21.5, 3.2, 0), (9, 7, 9.0 if s < 0 else 13.0), 0, STONE)
        b.block((s * 21.5, 3.2, 9.0 if s < 0 else 13.0), (9.8, 7.8, 1.4), 0, PALE, bottom=True)
    b.block((0, 2, 25.0), (37, 10.4, 5.0), 0.01, PALE, bottom=True)
    b.block((0, 1.9, 26.4), (36, 11.0, 1.6), 0.01, RED, bottom=True)
    for k in range(9):
        b.block(((k - 4) * 4.0, -3.45, 28.3), (2.3, 0.8, 1.5), 0, (TEAL, OCHRE)[k % 2], bottom=True)
    b.block((-2, 2, 30.0), (25, 8.4, 4.0), -0.01, STONE)
    b.lathe((-6, 1.6, 34.0), [(2.6, 0), (3.2, 1.0), (1.6, 2.2), (0, 2.6)], OCHRE, 12, pattern=39, id=3)
    R = (0.46, 0.36, 0.24)                                          # the tree on top
    b.tube([(7, 2, 30), (6.4, 2, 36), (4.6, 2, 41), (4.0, 2.2, 46)], (4.6, 2.9, 2.3, 1.2), R, 9, pattern=39, id=4)
    for x, y, z, r in ((4, 2, 50, 7.4), (-5, 0.5, 46, 6.0), (13, 3, 46.5, 6.4), (8, -4, 45.0, 5.2), (-1, 6, 47, 5.6), (18.5, 0, 42.0, 4.8), (-11.0, 2.0, 43.0, 4.4)):
        b.tube([(4.8, 2, 40), ((x + 5) / 2, (y + 2) / 2, z - 5.5), (x, y, z)], (1.5, 1.0, 0.5), R, 5, pattern=39, id=4)
        b.clump((x, y, z), r, np.asarray(GREENS[0]) * g.uniform(0.9, 1.5), 32, 2.8, 0.55)
    for q, r in (((8, 2, 33), (13.5, -3.6, 31.0), (16.6, -4.2, 24), (17.6, -4.0, 13), (19.5, -5.2, 4), (22, -7.5, 0)), 1.6), (((7, 0, 33), (7.4, -4.4, 30.5), (8.0, -4.6, 22), (6.7, -4.4, 12), (7.4, -5.0, 4), (5.6, -8, 0)), 1.25), (((9, -1, 32), (10.6, -4.6, 30), (12.0, -5.2, 25), (17.5, -5.4, 17), (15.0, -5.8, 7), (15.2, -8.5, 0)), 0.95), (((4, 0, 32), (-2.5, -4.4, 31.0), (-7.4, -4.6, 25), (-8.0, -4.0, 14), (-7.0, -4.8, 5), (-8.8, -7, 0)), 1.05), (((3, 0, 32), (-8, -4.6, 32.5), (-16.0, -4.6, 28.0), (-17.8, -3.6, 16), (-18.2, -4.0, 6), (-20.5, -6.4, 0)), 0.85), (((8, 4, 34), (17, 3, 32), (20.0, 2, 24), (20.5, 0, 13), (25, -1.6, 8), (27.6, -3, 0)), 1.2):
        b.tube(q, r * np.array((1.1, 1.0, 0.85, 0.75, 0.8, 0.9)), R, 6, pattern=39, id=4)
    for x, l in ((-4, 9), (0.5, 13), (3.2, 7), (-13, 6)):
        b.ivy((x, -3.8, 28.0), l, size=1.8)
    b.lamp((-6.2, -8.2, 0.5), 0.9)
    b.person((0.6, -10.5, 0.8), 3.0, (0.80, 0.70, 0.46), (0.26, 0.18, 0.10), arms=((0.7, -0.3, 0.8), (-0.4, 0, -0.9)))
    b.bush((-27.5, 1), 4.6, GREENS[3], 30)
    b.fern((-15.0, -9.5, 0.3), 6, GREENS[1], 8)
    b.broad((28, 4, 0.3), 8, GREENS[2], 7)
    b.tufts(32, 30, 16, 3.0, ring=0.65)


def giant_tree(b):
    """A tree so old that somebody lives between its roots"""
    b.patch(37, 18, MOSSY, 0.5, n=30)
    T = (0.30, 0.21, 0.13)
    mid = b.trunk((0, 4, 0), 7.4, 46, (-2.0, 0), 6, 10.0, T)
    for i, (x, y, z, r) in enumerate(((-2, 4, 54, 8.0), (-1.5, -3.5, 48.5, 6.2), (-15, 3, 50, 7.4), (12, 5, 51, 7.6), (-26, 2, 44.5, 6.4), (24, 3, 45.5, 6.8), (-10, -7, 46, 6.0), (8, -8, 46, 6.0), (17, -4, 43, 5.0), (-19, -5, 41.0, 5.0), (33, 4, 40, 5.0))):
        a = mid(30 + (i % 4) * 3.5)
        b.tube([a, a * 0.45 + np.array((x, y, z)) * 0.55 - (0, 0, 2.5), (x, y, z)], (2.4, 1.5, 0.6), T, 6, pattern=39, id=4)
        b.clump((x, y, z), r, np.asarray(GREENS[(1, 0, 3, 4)[i % 4]]) * b.rng.uniform(0.9, 1.3), 35, 2.8, 0.5)
    for x, y, z, l in ((-24, -2, 41, 15), (-14, -8, 39, 9), (14, -7, 41, 12), (23, -1, 41, 18), (30, 1, 37, 9)):
        b.ivy((x, y, z), l, size=2.0)
    for q, r in (((-6, -2, 9), (-13, -6, 5.5), (-20, -9, 2.4), (-28, -10, 0)), 2.4), (((6, -2, 9), (12, -7, 6.5), (19, -9.5, 2.6), (26, -13, 0)), 2.6), (((7, 2, 11), (16, 2, 7.0), (25, 0, 3.0), (33, -2, 0)), 2.4), (((-7, 3, 11), (-17, 3, 7.2), (-26, 1, 2.8), (-33, 1, 0)), 2.4):
        b.tube(q, r * np.array((1.1, 1.0, 0.75, 0.3)), T, 7, pattern=39, id=4)
    y = -4.6                                                        # the door with a round top, a window, a stove pipe
    with b.put((-0.2, y - 1.5, 0.6)):
        b.box((0, 1.6, 0), (7.4, 5.0, 9.6), T, taper=0.80, pattern=39, id=4)
        a = many(0, math.pi, 9)
        q = np.array([(2.0, 0), *[(2.0 * math.cos(t), 5.0 + 2.0 * math.sin(t)) for t in a], (-2.0, 0)])
        b.add([(x, -1.18, z) for x, z in q], np.tile((0, -1, 0), (len(q), 1)), [(0, i, i + 1) for i in range(1, len(q) - 1)], (0.58, 0.13, 0.05), pattern=33, id=3)
        b.tube([(x * 1.12, -1.2, z * 1.03) for x, z in q], 0.38, (0.72, 0.62, 0.42), 5, pattern=3)
        b.ball((1.2, -1.4, 3.4), 0.28, GOLD, 6, metal=1.0, rough=0.3)
        for k in range(3):
            b.block((0, -3.6 + 0.9 * k, -0.6 + 0.0 * k), (6.4 - 0.9 * k, 2.4, 0.5 + 0.45 * k), 0, PALE)
    b.lamp((3.6, -7.4, 6.2), 0.9)
    b.bar((3.6, -5.2, 8.9), (3.6, -7.5, 8.9), 0.18, IRON, 4)
    w = mid(17.5)
    b.bar((w[0], -1.5, 17.5), (w[0], -4.2, 17.5), 2.4, (0.72, 0.62, 0.42), 12, pattern=3)
    b.fan((w[0], -4.22, 17.5), (0, -1, 0), 1.9, (1.7, 1.0, 0.36), 12, pattern=255)
    for d in ((1, 0), (0, 1)):
        b.box((w[0], -4.3, 17.5 - (1.9 if d[1] else 0.15)), (3.8 if d[0] else 0.3, 0.2, 3.8 if d[1] else 0.3), BOARD)
    b.tube([(3.4, 2.5, 20.0), (7.6, 0.4, 21.0), (9.4, -0.2, 22.0), (9.6, -0.2, 26.0)], 0.8, (0.24, 0.24, 0.24), 7)
    b.cone((9.6, -0.2, 26.2), 1.4, 1.1, (0.24, 0.24, 0.24), 8)
    b.person((-7.5, -13.0, 0.4), 0.4, (0.88, 0.60, 0.10), hat=None, h=4.6, arms=((0.4, -0.3, 0.9), (-0.4, -0.2, -0.9)))
    for x, y_, c in ((9.5, -13.5, (0.90, 0.30, 0.04)), (11.5, -14.4, (0.94, 0.80, 0.45)), (-14, -13, (0.90, 0.62, 0.06)), (-12.4, -14, (0.88, 0.18, 0.04))):
        b.flower((x, y_, 0.3), 3.0, 1.5, c)
    b.fern((18, -12, 0.3), 5.5, GREENS[1], 8)
    b.broad((-24, -6, 0.3), 7, GREENS[3], 7)
    b.tufts(30, 36, 17, 3.0, ring=0.6)


def falls(b):
    """Water falls over ledges of rock into a clear pool; ferns, a tree that leans out"""
    g = b.rng
    b.patch(36, 19, MOSSY, 0.5, n=30)
    m, n = 15, 25                                                   # the rock
    T, U = np.meshgrid(many(0, 1, m), many(-1, 1, n), indexing="ij")
    H = 37 * (1 - 0.62 * np.abs(U + 0.05) ** 1.7) + 2.2 * np.sin(U * 9) + 1.6 * np.sin(U * 17 + 1)
    step_ = np.floor(T * 5 + 0.35 * np.sin(U * 7)) / 5
    gap = np.exp(-((U + 0.02) / 0.22) ** 4)
    ledge = 0.35 * T + 0.65 * step_
    Y = -5.0 + 15.0 * ledge + 7.5 * np.abs(U) ** 2.5 + (2.6 * np.sin(U * 13 + T * 5) + 1.9 * np.sin(U * 29 + T * 13)) * (1 - 0.7 * gap)
    b.surface(np.stack([U * 32 * (1 - 0.14 * T), Y, H * np.minimum(T * 1.12, 1) ** 0.9], 2), (0.52, 0.43, 0.30), out=(0, 40, 0), pattern=39, id=5, rough=0.95, shade=0.55 + 0.45 * T)
    q = np.stack([U[0] * 32 * 0.86, Y[-1], H[-1]], 1)               # its top and back
    b.surface(np.stack([q, q + (0, 6, 0.6), np.column_stack([q[:, 0], np.full(n, 18.0), np.zeros(n)])], 0), (0.22, 0.22, 0.12), out=(0, 5, 0), pattern=39, id=5, rough=0.95, shade=np.full((3, n), 0.8))
    for x0, w, z0, z1, y0, y1 in ((-0.8, 5.0, 37.5, 22.0, 4.8, -0.6), (0.2, 6.6, 22.3, 11.0, -0.8, -4.8), (0.6, 8.0, 11.3, 1.2, -5.0, -8.6)):
        t, u = np.meshgrid(many(0, 1, 9), many(-1, 1, 7), indexing="ij")
        y = np.where(t < 0.2, y0 + (y1 - y0) * 0.75 * t / 0.2, y0 + (y1 - y0) * (0.75 + 0.25 * (t - 0.2) / 0.8)) - 1.0 - 0.35 * np.cos(u * 6)
        z = np.where(t < 0.2, z0 - 1.2 * (t / 0.2) ** 2, z0 - 1.2 - (z0 - 1.2 - z1) * (t - 0.2) / 0.8)
        b.surface(np.stack([x0 + u * w * (0.85 + 0.25 * t), y, z], 2), (0.30, 0.42, 0.42), out=(0, 40, 10), along=30 + 120 * t + 5 * z0, across=110 + (u + 1) * 50, pattern=38, rough=0.35, shade=np.full(t.shape, 1.0))
        for s in (-1, 1):
            b.rock((x0 + s * w * 1.08, y1 + 0.6, z1 + 1.0), g.uniform(1.7, 2.6), n=6)
            b.rock((x0 + s * w * 0.95, y0 - 0.6, z0 - 0.6), g.uniform(1.4, 2.0), n=6)
    a, q = np.meshgrid(many(0, TAU, 23), many(0, 1, 5), indexing="ij")
    b.surface(np.stack([1.0 + (17 + 1.5 * np.sin(3 * a)) * q * np.cos(a), -11.2 + 6.6 * q * np.sin(a), np.full(a.shape, 0.95)], 2), (0.03, 0.15, 0.13), along=230 + 17 * q * np.cos(a), across=50 + 30 * q * np.sin(a), pattern=38, rough=0.1, shade=np.full(a.shape, 1.0))
    for i in range(18):
        e = i * TAU / 18 + g.uniform(-0.1, 0.1)
        b.rock((1.0 + 18.4 * math.cos(e), -11.2 + 7.0 * math.sin(e), 0.6), g.uniform(0.9, 2.2), n=5)
    for x, y, z, r in ((-24, 6, 17, 3.6), (-16.5, 3.4, 26.5, 3.4), (17, 4, 25.0, 3.6), (25, 7, 15, 4.0), (-10, 8, 36.0, 3.6), (9.5, 9, 36.5, 3.4), (-21, -2.6, 6.5, 2.8), (20.5, -2.8, 7.0, 3.0)):
        b.clump((x, y, z), r, GREENS[g.integers(5)], 20, 2.4, 0.65)
    for x, y, z, l in ((-13, 1.0, 29, 13), (12.8, 0.6, 28, 11), (19.0, 0.2, 20, 9), (-20.5, 0.6, 19, 9)):
        b.ivy((x, y, z), l, size=1.8)
    b.tree((-15, 10, 33), 17, 7.5, GREENS[1], 5, (-4, 0), 0.55, 22)
    b.small_palm((14.5, 10, 31), 15, 7.0, GREENS[3], (3, 0), 8)
    b.fern((-24, -7, 0.3), 6.5, GREENS[1], 8)
    b.broad((25, -7, 0.3), 7, GREENS[3], 7)
    b.person((-21.5, -14.0, 0.4), -0.9, (0.70, 0.12, 0.05), arms=((0.5, 0.1, -0.9), (-0.7, -0.4, 0.5)))
    b.tufts(26, 35, 18, 3.0, ring=0.75)


def camp(b):
    """The explorers' camp: two tents, a fire, a table with maps, a look-out tower"""
    b.patch(46, 18.5, (0.33, 0.24, 0.13), 0.4, n=34, kind=33)

    def tent(x, y, turn, w, l, h, c):
        with b.put((x, y, 0.3), turn):
            t = many(0, 1, 5)
            for s in (-1, 1):
                V = np.stack([np.stack([s * w * (1 - t) * (1 - 0.10 * np.sin(math.pi * t)), np.full(5, y_), h * t - 0.5 * np.sin(math.pi * t) * (abs(y_) < 1)], 1) for y_ in (-l, 0, l)], 0)
                b.surface(V, c, out=(0, 0, 0), pattern=4, rough=0.95)
                f = [(s * w * 0.96, -l * 0.98, 0), (0, -l * 0.98, h * 0.97), (s * 0.55, -l * 0.98, h * 0.55), (s * (w * 0.55), -l * 1.10, 0)]          # the flaps are turned back
                b.quad(f, np.asarray(c) * 0.82, pattern=4)
                b.bar((s * w * 1.0, -l, 0), (0, -l, h), 0.24, BOARD, 5, pattern=3)
                for y_ in (-l, l):
                    b.bar((s * w * 0.55, y_, h * 0.46), (s * w * 1.45, y_ * 1.12, 0), 0.07, ROPE, 3)
                    b.wood((s * w * 1.45, y_ * 1.12, 0), (s * w * 1.52, y_ * 1.14, 1.0), 0.16)
            b.add([(-w, l, 0), (w, l, 0), (0, l, h)], np.tile((0, 1, 0), (3, 1)), [(0, 1, 2)], np.asarray(c) * 0.8, pattern=4)
            b.add([(-w * 0.9, -l * 0.6, 0.05), (w * 0.9, -l * 0.6, 0.05), (0, -l * 0.6, h * 0.85)], np.tile((0, -1, 0), (3, 1)), [(0, 1, 2)], (0.05, 0.04, 0.03))
            b.bar((0, -l * 1.12, h), (0, l * 1.05, h), 0.28, BOARD, 5, pattern=3)
            b.box((0, -l * 0.95, 0), (w * 0.9, l * 0.7, 0.9), (0.30, 0.12, 0.05), pattern=4)
    tent(-27, 2, 0.18, 9.0, 8.5, 13.0, CANVAS)
    tent(-5, 5, -0.12, 7.6, 7.5, 11.0, (0.72, 0.36, 0.08))
    z, x0, y0 = 30, 27, 4                                           # the tower
    foot = [(x0 + s * 8.0, y0 + t * 6.6) for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    head = [(x0 + s * 5.4, y0 + t * 5.0) for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    at = lambda i, k: np.array((*(np.array(foot[i % 4]) * (1 - k / z) + np.array(head[i % 4]) * k / z), k))
    for i in range(4):
        b.bar(at(i, 0), at(i, 42), 0.62, BOARD, 6, pattern=3)
        for k in (10, 20):
            b.bar(at(i, k), at(i + 1, k), 0.38, BARK, 5, pattern=3)
        for k in (0.5, 10, 20):
            b.bar(at(i, k), at(i + 1, k + 9.5), 0.28, BARK, 4, pattern=3)
            b.bar(at(i + 1, k), at(i, k + 9.5), 0.28, BARK, 4, pattern=3)
    b.box((x0, y0, z - 0.5), (14.6, 13.6, 0.9), np.asarray(BOARD) * 1.2, pattern=3, bottom=True)
    for a, c in ((0, 1), (1, 2), (2, 3), (3, 0)):
        p, q = at(a, z), at(c, z)
        for h in (1.8, 3.6):
            b.bar(p + (0, 0, h), q + (0, 0, h), 0.30, BARK, 5, pattern=3)
    b.thatch((x0, y0, 41), 10.0, 8.5, THATCH, 12)
    b.ladder((x0 - 2.0, -7.0, 0), (x0 - 1.4, -2.9, z), 3.0, 1.9)
    b.person((x0 + 1.4, y0 - 4.2, z + 0.4), 0.2, (0.62, 0.14, 0.05), h=5.4, arms=((0.35, -0.5, 0.75), (-0.35, -0.5, 0.75)))
    b.wood((x0, y0, 49), (x0, y0, 57), 0.24)
    t, u = np.meshgrid(many(0, 1, 6), many(0, 1, 2), indexing="ij")
    b.surface(np.stack([x0 + 7.5 * t, y0 + 0.9 * np.sin(t * 5), 53 + 3.6 * u + 0.3 * np.sin(t * 4)], 2), np.where((t < 0.35)[..., None], (0.88, 0.82, 0.66), (0.80, 0.24, 0.04)), pattern=4, shade=np.full(t.shape, 1.0), out=(x0, 90, 0))
    b.fire((-15.5, -11, 0.4), 1.9)
    b.bar((-19.6, -14.4, 1.3), (-11.6, -16.0, 1.3), 0.95, BARK, 7, pattern=39, id=4)
    b.person((-20.4, -8.6, 0.4), 0.8, (0.10, 0.34, 0.33), sit=False, arms=((0.3, -0.9, 0), (-0.4, 0, -0.9)))
    b.box((6.5, -8.5, 4.0), (9, 5.4, 0.5), BOARD, 0.08, pattern=3, bottom=True)                       # the table
    for s in (-1, 1):
        for t_ in (-1, 1):
            b.wood((6.5 + s * 3.8, -8.5 + t_ * 1.9, 0), (6.5 - s * 0.8 + s * 3.8, -8.5 + t_ * 1.9, 4.0), 0.26)
    b.box((6.2, -8.6, 4.5), (5.4, 3.6, 0.1), (0.88, 0.78, 0.54), 0.2, pattern=4)
    b.lamp((9.6, -8.0, 4.5), 0.8)
    b.person((6.8, -4.6, 0.4), 0.0, (0.80, 0.72, 0.50), h=5.6, arms=((0.35, -0.8, -0.2), (-0.35, -0.8, -0.3)))
    b.boxed((14.5, -10.5, 0.4), 4.0, turn=0.25)
    b.boxed((15.0, -10.5, 3.6), 2.8, turn=-0.2, color=(0.52, 0.36, 0.18))
    b.boxed((18.6, -12.4, 0.4), 2.8, turn=0.6, color=(0.20, 0.27, 0.14))
    b.small_palm((-39, 7, 0), 25, 9.5, GREENS[1], (-1.5, 0), 8)
    b.broad((40.5, -7, 0.3), 8, GREENS[3], 6)
    b.fern((-39, -7, 0.3), 5.5, GREENS[1], 7)
    b.tufts(40, 45, 17.6, 3.0, ring=0.8)


def stilt_village(b):
    """Houses on poles above dark water, joined by a walkway, a boat below"""
    b.patch(47, 19, MOSSY, 0.0, n=36, wild=0.06, up=(0.5, 0.6, 0.9, 1.0, -0.1))
    a, q = np.meshgrid(many(0, TAU, 33), many(0, 1, 5), indexing="ij")
    b.surface(np.stack([(41 + 1.6 * np.sin(4 * a)) * q * np.cos(a), -0.8 + (15.2 + 0.7 * np.sin(5 * a)) * q * np.sin(a), 1.15 + 0 * a], 2), (0.03, 0.15, 0.13), along=300 + 41 * q * np.cos(a), across=50 + 32 * q * np.sin(a), pattern=38, rough=0.1, shade=np.full(a.shape, 1.0))
    for x, y, z, w, d, h, roof, wall, c in ((-28, 4, 9.5, 15, 11, 7.4, 8.6, (0.62, 0.44, 0.20), THATCH), (1, 6, 13.5, 17, 11, 8.0, 11.0, (0.10, 0.33, 0.33), (0.58, 0.38, 0.13)), (28, 4, 8.0, 14, 10.5, 7.0, 8.0, (0.58, 0.17, 0.06), (0.42, 0.27, 0.11))):
        for s in (-1, 0, 1):
            for t in (-1, 1):
                b.wood((x + s * (w / 2 - 0.6), y + t * (d / 2 - 0.4), 0.5), (x + s * (w / 2 - 0.8), y + t * (d / 2 - 0.4), z), 0.50, BARK, 6)
        for s in (-1, 1):
            b.wood((x + s * (w / 2 - 0.6), y - d / 2 + 0.4, 2.0), (x, y - d / 2 + 0.4, z - 0.5), 0.26, BARK, 4)
        b.box((x, y - 1.4, z - 0.6), (w + 2.2, d + 4.6, 0.7), BOARD, pattern=3, bottom=True)
        b.box((x, y + 0.6, z + 0.1), (w - 1.6, d - 2.6, h), wall, pattern=33, id=3)
        f = y + 0.6 - (d - 2.6) / 2
        b.box((x - w * 0.18, f - 0.02, z + 0.1), (3.0, 0.3, h * 0.80), (0.025, 0.018, 0.012))
        b.box((x + w * 0.20, f - 0.02, z + h * 0.40), (3.4, 0.3, 2.4), (1.5, 0.82, 0.28), pattern=255)
        for p, e in ((-0.18, 3.6), (0.20, 4.0)):
            b.box((x + w * p, f - 0.15, z + (0.82 if p < 0 else 0.76) * h), (e, 0.5, 0.45), (0.86, 0.76, 0.52), bottom=True, pattern=3)
        b.box((x + w * 0.20, f - 0.25, z + h * 0.34), (4.0, 0.8, 0.45), (0.86, 0.76, 0.52), bottom=True, pattern=3)
        b.gable((x, y + 0.2, z + h - 0.3), w, d, roof, c, 1.6)
        rail(b, [(x + k * (w / 2 + 0.8), y - 1.4 - (d + 4.6) / 2 + 0.3, z) for k in ((0.05, 0.45, 1.0) if x < 0 else (-1.0, -0.45, 0.0, 0.5, 1.0))], 2.6, 0.18, BARK)
    for A, B in (((-19.6, 0.0, 9.3), (-8.2, 1.4, 13.2)), ((10.2, 1.4, 13.2), (20.4, 0.0, 7.8))):          # walkways
        A, B = np.array(A), np.array(B)
        m = 9
        for i in range(m):
            p = A + (B - A) * (i + 0.5) / m - np.array((0, 0, 3.0)) * ((i + 0.5) / m) * (1 - (i + 0.5) / m)
            b.box(p - (0, 0, 0.3), (1.0, 3.2, 0.35), np.asarray(BOARD) * b.rng.uniform(0.8, 1.4), pattern=3, bottom=True)
        for s in (-1, 1):
            b.rope(A + (0, s * 1.6, 2.6), B + (0, s * 1.6, 2.6), 0.75, 0.18)
            b.rope(A + (0, s * 1.6, 0), B + (0, s * 1.6, 0), 0.75, 0.18)
    b.ladder((-33.5, -8.6, 0.8), (-33.0, -6.4, 9.6), 2.6, 1.7, 0.2, BARK)
    b.person((3.8, -4.0, 13.7), 0.1, (0.86, 0.60, 0.10), arms=((0.5, -0.5, 0.6), (-0.5, -0.2, -0.9)))
    b.person((25.0, -4.6, 8.2), -0.3, (0.88, 0.82, 0.66), hat=None, skin=2, h=4.0)
    b.rope((-21, -3.6, 12.0), (-8.6, -2.2, 16.6), 0.5, 0.10)        # the washing
    for t, c in ((0.25, (0.84, 0.80, 0.68)), (0.48, (0.72, 0.13, 0.05)), (0.72, (0.88, 0.60, 0.12))):
        p = np.array((-21, -3.6, 12.0)) * (1 - t) + np.array((-8.6, -2.2, 16.6)) * t - (0, 0, 2.0 * t * (1 - t))
        b.quad([p + (-1.1, 0, -2.8), p + (1.1, 0.3, -2.6), p + (1.1, 0, 0.1), p + (-1.1, 0, -0.2)], c, pattern=4)
    with b.put((7.0, -10.8, 0.5), 0.12, 0.62):                      # a boat
        t, u = np.meshgrid(many(-1, 1, 13), many(-1, 1, 7), indexing="ij")
        w = 3.2 * (1 - np.abs(t) ** 2.6) ** 0.8 + 0.04
        V = np.stack([15 * t, w * np.sign(u) * np.abs(u) ** 0.75, 0.6 + 3.6 * np.abs(u) ** 2.4 + 3.2 * np.abs(t) ** 4 * (0.35 + 0.65 * np.abs(u))], 2)
        b.surface(V, (0.56, 0.30, 0.08), out=(0, 0, 9), pattern=3)
        b.surface(V * (0.97, 0.88, 1) + (0, 0, 0.4), (0.20, 0.11, 0.05), out=(0, 0, 0), pattern=3)
    b.person((4.6, -11.2, 1.8), 1.3, (0.10, 0.32, 0.42), arms=((0.3, -0.7, 0.3), (-0.3, -0.7, -0.2)))
    b.bar((2.0, -11.6, 9.5), (4.0, -13.2, 0.9), 0.14, STRAW, 4)
    for x, y in ((-18, -9), (-14.5, -11.5), (20, -10), (24.5, -8.6), (17, -7)):
        b.fan((x, y, 1.35), (0.05, -0.1, 1), 1.9, (0.12, 0.34, 0.05), 9, pattern=21)
    b.flower((-18, -9, 1.3), 0.6, 1.3, (0.94, 0.84, 0.60))
    b.small_palm((-41, 6, 0.6), 31, 10, GREENS[1], (-1, 0), 8, True)
    b.small_palm((41, 5, 0.6), 25, 9.5, GREENS[3], (2, 0), 8)
    b.tufts(42, 45.5, 18, 4.2, ring=0.9, z=0.6)


def lotus(b):
    """LOW: a round pond with lotus flowers, stepping stones and a heron"""
    b.patch(41, 19.5, MOSSY, 0.0, n=34, wild=0.07, up=(0.4, 0.4, 0.8, 1.1, -0.1))
    a, q = np.meshgrid(many(0, TAU, 33), many(0, 1, 5), indexing="ij")
    b.surface(np.stack([(33.5 + 2 * np.sin(3 * a + 1)) * q * np.cos(a), (14.4 + 0.9 * np.sin(4 * a)) * q * np.sin(a), 1.05 + 0 * a], 2), (0.03, 0.15, 0.13), along=300 + 33 * q * np.cos(a), across=50 + 32 * q * np.sin(a), pattern=38, rough=0.08, shade=np.full(a.shape, 1.0))
    g = b.rng
    for i in range(30):                                             # stones round it
        e = i * TAU / 30 + g.uniform(-0.08, 0.08)
        b.rock((36.0 * math.cos(e), 15.9 * math.sin(e), 0.8), g.uniform(1.2, 2.6), (0.36, 0.35, 0.29), n=6)
    for i in range(8):                                              # the way over the water
        t = i / 7
        b.ball((-30 + 53 * t, -7 + 16 * t + 2.0 * math.sin(i * 1.9), 1.0), 3.0 + 0.4 * math.sin(i * 3), (0.50, 0.46, 0.36), 9, squash=0.27, pattern=39, id=3)
    pads = [(-20, -9, 3.4), (-13, -11.5, 2.6), (-9, -7.6, 3.6), (0, -10.5, 3.8), (5.6, -7.2, 2.8), (12, -9.6, 3.6), (18.6, -6.4, 3.0), (24, -3.0, 3.4), (-24, 4.5, 3.6), (-14, 7.5, 3.0), (2.5, -1.0, 2.6), (27.5, 3.0, 2.4)]
    for i, (x, y, r) in enumerate(pads):
        t = many(0.25, TAU - 0.25, 13) + i
        V = np.vstack([[(x, y, 1.45)], np.stack([x + r * np.cos(t), y + r * 0.85 * np.sin(t), 1.55 + 0.35 * np.sin(t * 2) ** 2 + 0.25], 1)])
        b.add(V, np.tile((0, -0.15, 1), (14, 1)), [(0, k, k + 1) for k in range(1, 13)], np.vstack([[(0.30, 0.42, 0.10)], np.tile((0.07, 0.26, 0.04), (13, 1))]), rough=0.35, shade=1.0)
    for x, y, h, r, c in ((-18.5, -8.0, 3.4, 3.0, (0.93, 0.70, 0.55)), (1.5, -9.6, 4.6, 3.4, (0.94, 0.88, 0.74)), (13.0, -8.4, 3.2, 2.7, (0.92, 0.50, 0.32)), (-22.5, 5.4, 6.2, 3.2, (0.94, 0.88, 0.74)), (24.8, -2.0, 5.0, 3.0, (0.93, 0.70, 0.55))):
        b.bar((x, y, 1.0), (x, y, h), 0.28, GREENS[1], 5)
        for ring, (n, lift, big) in enumerate(((9, 0.35, 1.0), (8, 0.95, 0.90), (6, 2.0, 0.78))):
            e = np.arange(n) * TAU / n + ring * 0.4
            D = np.stack([np.cos(e), np.sin(e), np.full(n, lift)], 1)
            b.leaves(np.tile((x, y, h), (n, 1)) + D * 0.3, D, -D * 0.5 + (0, 0, 1.2), r * big, r * 0.55 * big, np.asarray(c) * (1.05 - 0.12 * ring), 1.0, -0.12)
        b.cylinder((x, y, h + 0.4), 0.5, 0.7, (0.86, 0.62, 0.08), 7, r2=0.8)
    with b.put((-3.5, 5.0, 1.0), 0.7, 1.25):                        # the heron
        W = (0.86, 0.85, 0.80)
        for s in (-1, 1):
            b.tube([(s * 0.5, 0.0, 0), (s * 0.5, 0.3, 3.4), (s * 0.5, 0.0, 6.4)], 0.15, (0.25, 0.18, 0.08), 4)
        b.tube([(0, 4.4, 5.6), (0, 2.6, 6.4), (0, 0.6, 7.2), (0, -1.0, 8.0), (0, -1.9, 9.6), (0, -1.1, 11.4), (0, -1.0, 13.0), (0, -1.8, 13.8), (0, -2.5, 13.7)], (0.1, 0.8, 1.45, 1.1, 0.55, 0.38, 0.36, 0.55, 0.3), W, 8, rough=0.8)
        b.tube([(0, -2.4, 13.7), (0, -5.2, 13.2)], (0.28, 0.03), (0.92, 0.55, 0.06), 5)
        b.leaves([(0, -1.2, 14.1)], [(0, 1, -0.2)], [(0, 0, 1)], 3.0, 0.5, (0.05, 0.05, 0.06), 1.0)
        for s in (-1, 1):
            b.leaves([(s * 1.0, -0.4, 8.0)], [(s * 0.1, 1, -0.38)], [(s, 0, 0.4)], 5.0, 2.4, (0.36, 0.42, 0.46), 1.0, 0)
            b.ball((s * 0.42, -2.0, 14.0), 0.13, (0.01, 0.01, 0.01), 5)
    for i in range(26):                                             # reeds
        x, y = (-33 + g.normal() * 2.6, 6 + g.normal() * 3) if i < 13 else (31 + g.normal() * 2.4, 8 + g.normal() * 2.2)
        h = g.uniform(8, 16)
        b.bar((x, y, 0.5), (x + 0.6, y - 0.4, h), 0.13, GREENS[3], 3)
        b.leaves([(x, y, 0.5), (x, y, 0.5)], [(0.25, -0.1, 1), (-0.3, 0.1, 1)], [(0, -1, 0.3)] * 2, h * 0.8, 0.8, np.asarray(GREENS[1]) * 1.2, 0.95, 0.1, True)
        if i % 2:
            b.bar((x + 0.6, y - 0.4, h - 0.4), (x + 0.7, y - 0.45, h + 2.2), 0.42, (0.30, 0.14, 0.05), 6)
    b.tufts(30, 40, 18.6, 3.4, ring=0.92)


def glade(b):
    """LOW: a meadow full of flowers, a winding path, a bench, butterflies, a picnic"""
    b.patch(44, 19, LAWN, 0.6, n=34, kind=21, wild=0.10)
    way = np.array([(-12 + 5 * math.sin(t * 5) + 26 * t, -18 + 35 * t) for t in many(0, 1, 14)])
    b.ribbon(way, 5.4, (0.56, 0.42, 0.23), 0.78, pattern=39, id=3, shade=0.95)
    g = b.rng
    for i in range(6):                                             # stones beside the path
        k = way[1 + 2 * i]
        b.rock((k[0] + (3.2 if i % 2 else -3.4), k[1], 0.8), g.uniform(0.5, 0.9), (0.46, 0.43, 0.35), n=5)
    beds = [(-32, -7, (0.88, 0.14, 0.03), 5.6), (-21, 3, (0.94, 0.64, 0.05), 7.2), (12, -9, (0.92, 0.86, 0.68), 4.6), (26, -3, (0.88, 0.36, 0.04), 6.6), (33, 7, (0.90, 0.76, 0.12), 8.4), (-34, 9, (0.92, 0.86, 0.68), 8.0), (8, 10, (0.86, 0.10, 0.03), 7.4), (-9, -10, (0.94, 0.62, 0.06), 3.8)]
    for x, y, c, h in beds:
        for i in range(8):
            e, d = i * 2.4, math.sqrt((i + 0.5) / 8)
            b.flower((x + 6.0 * d * math.cos(e), y + 4.4 * d * math.sin(e), 0.4), h * g.uniform(0.55, 0.95), 2.3, np.asarray(c) * g.uniform(0.85, 1.05), 5)
    b.tufts(110, 41, 17.5, 3.4, ring=0.2, color=(0.16, 0.34, 0.03))
    with b.put((19, 7, 0.4), -0.35):                                # a bench of half a trunk
        b.bar((-5.0, 0, 2.2), (5.0, 0, 2.2), 1.3, BARK, 9, pattern=39, id=4)
        b.box((0, 0, 2.7), (10.2, 2.7, 0.7), (0.60, 0.42, 0.20), pattern=3, bottom=True)
        b.bar((-5.0, 1.7, 5.4), (5.0, 1.7, 5.4), 0.8, BARK, 8, pattern=39, id=4)
        for s in (-1, 1):
            b.wood((s * 3.6, 1.5, 0), (s * 3.6, 1.8, 5.4), 0.5)
            b.rock((s * 3.6, 0, 0.4), 1.4, n=6)
        b.person((1.4, -0.3, 2.4), 0.1, (0.72, 0.14, 0.06), sit=True, h=5.4, arms=((0.3, -0.9, -0.2), (-0.3, -0.9, -0.2)))
    for x, y, z, a, c in ((-24, -4, 12, 0.5, (0.04, 0.30, 0.78)), (6, 0, 14.5, 2.2, (0.94, 0.56, 0.05)), (29, -6, 12.5, -0.7, (0.92, 0.88, 0.72)), (-6, 5, 17.0, 1.2, (0.86, 0.24, 0.04))):
        with b.put((x, y, z), a, 1.0, 0.35):
            b.tube([(0, 0.9, 0), (0, -0.9, 0.1)], (0.10, 0.20), (0.03, 0.02, 0.02), 5)
            for s in (-1, 1):
                b.leaves([(0, -0.2, 0.1), (0, 0.1, 0.1)], [(s, -0.55, 0.75), (s, 0.7, 0.6)], [(-s, 0, 1)] * 2, (3.0, 2.3), (2.0, 1.7), [c, np.asarray(c) * 0.6], 1.0, 0)
    b.tree((-37, 10, 0.3), 21, 7.0, (0.62, 0.22, 0.02), 5, (2, 0), 0.55, 20)
    b.tree((38, 11, 0.3), 16, 6.0, GREENS[1], 3, (-1, 0), 0.6, 22)
    b.fern((3, 14, 0.3), 6, GREENS[1], 8)
    b.lathe((-20, -11.5, 0.4), [(2.6, 0), (2.3, 2.6), (2.35, 3.0)], BARK, 10, pattern=39, id=4)       # a stump with a cup and fruit
    b.fan((-20, -11.5, 3.4), (0, 0, 1), 2.35, (0.62, 0.44, 0.22), 10, pattern=3)
    for x, y, r, c in ((-20.6, -11.8, 0.7, (0.90, 0.42, 0.04)), (-19.4, -12.2, 0.6, (0.74, 0.07, 0.03)), (-19.6, -10.8, 0.7, (0.36, 0.46, 0.05))):
        b.ball((x, y, 3.4 + r), r, c, 7, rough=0.4)


def bamboo(b):
    """Tall bamboo, a path to a small wooden gate, stone lanterns, a panda that eats"""
    b.patch(32, 18, (0.20, 0.20, 0.06), 0.5, n=24)
    g = b.rng
    for i in range(7):
        b.lathe((-1.5 + 2.4 * math.sin(i * 0.9), -15 + 4.4 * i, 0.3), [(2.7, 0), (2.4, 0.55), (0, 0.75)], (0.50, 0.46, 0.36), 9, pattern=39, id=3)
    spots = [(s * g.uniform(8, 28), g.uniform(-4, 14)) for s in (-1, 1) for _ in range(11)] + [(-26, -9), (27, -7), (-4, 14.5), (3.5, 15)]
    for x, y in spots:
        h = g.uniform(38, 57) if y > 0 else g.uniform(30, 44)
        lean = np.array((np.sign(x) * g.uniform(-1, 4.5), g.uniform(-2.5, 1.0)))
        t = many(0, 1, 6)
        r = g.uniform(0.62, 1.0)
        c = np.array((BAMBOO, (0.24, 0.36, 0.05), (0.56, 0.48, 0.12))[g.integers(3)]) * g.uniform(0.85, 1.2)
        M = np.stack([x + lean[0] * t ** 2.2, y + lean[1] * t ** 2.2, h * t], 1)
        b.tube(M, r * (1 - 0.65 * t), c, 4, rough=0.4)
        for k in range(1, 5):
            b.lathe(tuple(M[k] - (0, 0, 0.2)), [(r * (1.18 - 0.7 * t[k]), 0), (r * (1.18 - 0.7 * t[k]), 0.4)], c * 0.5, 4)
        k = 15                                                      # its leaves
        q = g.uniform(0.52, 1.0, k)
        a = g.uniform(0, TAU, k)
        p = np.stack([np.interp(q, t, M[:, j]) for j in range(3)], 1)
        D = np.stack([np.cos(a), np.sin(a), g.uniform(-0.5, 0.35, k)], 1)
        b.leaves(p + D * 0.8, D, np.stack([0.3 * np.cos(a), -0.4 + 0 * a, 1 + 0 * a], 1), g.uniform(3.2, 6.0, k), 1.25, np.array((0.17, 0.33, 0.04)) * g.uniform(0.7, 1.5, (k, 1)), 0.95, 0.35)
    V = (0.62, 0.10, 0.04)                                          # the gate
    for s in (-1, 1):
        b.bar((-1 + s * 5.6, 3, 0), (-1 + s * 5.0, 3, 15.5), 0.85, V, 8, pattern=3)
        b.block((-1 + s * 5.6, 3, 0), (2.6, 2.6, 1.4), 0, DARK)
        b.block((-1 + s * 7.4, -9.5, 0.3), (3.4, 3.4, 1.0), 0, STONE)                                  # stone lanterns
        b.lathe((-1 + s * 7.4, -9.5, 1.3), [(0.9, 0), (0.75, 3.0), (1.6, 3.6)], STONE, 8, pattern=39, id=3)
        b.cylinder((-1 + s * 7.4, -9.5, 4.9), 1.0, 1.7, (1.8, 0.98, 0.30), 8, pattern=255)
        for k in range(4):
            e = k * TAU / 4 + 0.78
            b.bar((-1 + s * 7.4 + 1.1 * math.cos(e), -9.5 + 1.1 * math.sin(e), 4.9), (-1 + s * 7.4 + 1.1 * math.cos(e), -9.5 + 1.1 * math.sin(e), 6.6), 0.28, STONE, 4)
        b.lathe((-1 + s * 7.4, -9.5, 6.6), [(2.4, 0), (1.2, 1.1), (0.5, 1.5), (0.6, 2.1), (0, 2.6)], STONE, 8, pattern=39, id=3)
    b.box((-1, 3, 11.6), (13.0, 1.0, 1.1), V, pattern=3, bottom=True)
    b.tube([(-9.6, 3, 16.8), (-6, 3, 15.8), (-1, 3, 15.5), (4, 3, 15.8), (7.6, 3, 16.8)], (0.95, 0.95, 0.95, 0.95, 0.95), V, 6, pattern=3)
    b.tube([(-10.2, 3, 18.0), (-6, 3, 16.9), (-1, 3, 16.6), (4, 3, 16.9), (8.2, 3, 18.0)], (0.7, 0.85, 0.85, 0.85, 0.7), (0.06, 0.06, 0.06), 6)
    b.box((-1, 2.6, 12.6), (2.2, 0.6, 2.9), OCHRE, pattern=3, bottom=True)
    with b.put((16.5, -10.5, 0.4), -0.35, 1.15):                    # the panda
        W, K = (0.86, 0.83, 0.76), (0.035, 0.032, 0.03)
        b.tube([(0, 0.4, 0), (0, 0.5, 1.6), (0, 0.3, 3.6), (0, 0, 5.2), (0, 0, 5.9)], (2.2, 2.9, 2.5, 1.7, 0.6), W, 10, pattern=3)
        b.lathe((0, 0.1, 3.9), [(2.45, 0), (2.25, 0.7), (1.8, 1.3)], K, 10, pattern=3)
        b.ball((0, -0.5, 7.0), 2.1, W, 11, squash=0.88, pattern=3)
        b.ball((0, -2.3, 6.5), 0.85, W, 7, squash=0.8)
        b.ball((0, -3.05, 6.75), 0.30, K, 6)
        for s in (-1, 1):
            b.ball((s * 1.55, -0.1, 8.7), 0.75, K, 6)
            b.ball((s * 0.85, -2.10, 7.25), 0.58, K, 6)
            b.ball((s * 0.82, -2.62, 7.35), 0.16, W, 5)
            b.tube([(s * 1.4, -1.0, 1.0), (s * 2.0, -3.0, 0.9), (s * 2.1, -4.2, 1.2)], (1.15, 1.05, 0.95), K, 7, pattern=3)
            b.ball((s * 2.1, -4.7, 1.3), 0.75, (0.25, 0.19, 0.16), 6)
            b.tube([(s * 2.1, -0.2, 4.6), (s * 2.7, -1.8, 3.6), (s * 1.1, -2.9, 4.4)], (0.9, 0.8, 0.7), K, 7, pattern=3)
        b.tube([(-2.6, -3.1, 3.6), (2.6, -3.4, 5.4)], 0.22, (0.36, 0.46, 0.07), 5)
        b.leaves([(2.6, -3.4, 5.4)] * 3, [(1, 0, 0.6), (1, -0.4, 0), (0.6, 0, 1)], [(0, -1, 0.5)] * 3, 2.2, 0.8, GREENS[3], 1.0)
    b.fern((-17, -11, 0.3), 5.5, GREENS[1], 6)
    b.tufts(25, 31, 17, 3.0, ring=0.7)


def dig(b):
    """LOW: a dig: a floor of coloured stones comes to light, strings, a ladder, a barrow, diggers"""
    b.patch(41, 19, (0.42, 0.28, 0.14), 0.0, n=34, wild=0.07, up=(0.35, 0.35, 0.35, 0.5, -0.1), kind=33)
    g = b.rng
    n = 40                                                          # the wall of earth round the pit
    a = many(0, TAU, n + 1)
    e = 1 + 0.05 * np.sin(a * 5) + 0.03 * np.sin(a * 9)
    rows = [np.stack([37.5 * k * e * np.cos(a), 17.2 * k2 * e * np.sin(a), np.full(n + 1, z) * (0.35 + 0.65 * np.clip(0.5 + 0.9 * np.sin(a), 0, 1))], 1) for k, k2, z in ((0.80, 0.76, 0.4), (0.84, 0.80, 3.4), (0.92, 0.89, 4.0), (1.02, 1.04, 0.2))]
    b.surface(np.stack(rows), (0.33, 0.20, 0.095), pattern=33, id=0, rough=0.95, shade=np.full((4, n + 1), 0.9))
    for ring, (r, c) in enumerate(((13.4, PALE), (11.6, (0.10, 0.30, 0.30)), (9.0, (0.84, 0.72, 0.46)), (6.4, (0.58, 0.13, 0.05)), (3.6, OCHRE))):          # a sun of coloured stones
        t = many(0, TAU, 33)
        w = r * (1 + (0.10 * np.sign(np.sin(t * 8)) if ring in (1, 3) else 0))
        z = 0.62 + 0.10 * ring
        b.add(np.vstack([[(-5, -1.0, z)], np.stack([-5 + w * np.cos(t), -1.0 + 0.72 * w * np.sin(t), 0 * t + z], 1)]), np.tile((0, 0, 1), (34, 1)), [(0, k, k + 1) for k in range(1, 33)], c, pattern=39, id=3, shade=1.0)
    for k in range(8):
        e_ = k * TAU / 8
        b.leaves([(-5 + 4.0 * math.cos(e_), -1.0 + 2.9 * math.sin(e_), 1.12)], [(math.cos(e_), 0.72 * math.sin(e_), 0)], [(0, 0, 1)], 4.6, 1.8, OCHRE, 1.0, 0)
    for x, y in ((-24, -9), (-24, 6), (14, -9), (14, 6), (-5, -11), (-5, 9)):                          # pegs and strings
        b.wood((x, y, 0), (x, y, 3.0), 0.24, STRAW)
    for p, q in (((-24, -9), (-5, -11)), ((-5, -11), (14, -9)), ((-24, 6), (-5, 9)), ((-5, 9), (14, 6)), ((-24, -9), (-24, 6)), ((14, -9), (14, 6))):
        b.rope((*p, 2.7), (*q, 2.7), 0.12, 0.07, (0.90, 0.88, 0.80), 3)
    with b.put((22.5, 3.0, 0.2), -0.35, 1, -0.18, 0.12):            # half out of the earth: a stone hand
        S = (0.66, 0.58, 0.42)
        b.block((0, 0, -1), (8.5, 4.6, 8.0), 0, S)
        for i, h in enumerate((8.0, 9.6, 9.0, 7.0)):
            b.block((-3.2 + 2.15 * i, 0, 7.0), (1.9, 3.4, h * 0.55), 0, S, taper=0.96)
            b.block((-3.2 + 2.15 * i, -0.3 * (i % 2), 7.0 + h * 0.55), (1.8, 3.2, h * 0.45), 0, np.asarray(S) * 1.08, taper=0.72)
        with b.put((-4.4, -0.4, 2.5), 0, 1, 0, -0.65):
            b.block((0, 0, 0), (2.4, 3.2, 6.4), 0, S, taper=0.75)
        b.bar((0, -2.2, 3.4), (0, -2.6, 3.4), 2.0, TEAL, 12, pattern=39, id=3)
        b.fan((0, -2.62, 3.4), (0, -1, 0), 1.5, OCHRE, 12)
    b.person((-13.5, -9.4, 0.5), 1.2, (0.86, 0.78, 0.56), arms=((0.5, -0.8, -0.6), (-0.4, -0.8, -0.7)))
    b.person((14.8, -3.6, 0.5), 1.6, (0.12, 0.34, 0.40), arms=((0.5, -0.4, 0.8), (-0.5, -0.4, 0.8)))
    b.person((-29.5, -2.5, 3.0), -0.7, (0.72, 0.15, 0.05), arms=((0.8, -0.2, 0.2), (-0.4, 0, -0.9)))
    b.ladder((-26.6, 6.2, 0.4), (-29.8, 8.8, 6.0), 2.6, 1.3, 0.2, BOARD)
    with b.put((3.5, -12.2, 0.5), 0.5):                             # a barrow with earth
        b.box((0, 0, 1.6), (5.4, 3.4, 1.9), (0.10, 0.32, 0.32), taper=1.25, bottom=True)
        b.ball((0, 0, 3.4), 2.5, (0.36, 0.23, 0.12), 8, squash=0.5, bumps=0.1, pattern=39, id=5)
        with b.put((3.9, 0, 1.2), 0, 1, math.pi / 2):
            b.lathe((0, 0, -0.35), [(0.3, 0), (1.2, 0), (1.2, 0.7), (0.3, 0.7)], IRON, 10)
        for s in (-1, 1):
            b.wood((3.9, s * 0.6, 1.2), (-5.2, s * 1.6, 3.4), 0.2, BOARD)
            b.wood((-1.8, s * 1.3, 0), (-1.6, s * 1.4, 2.0), 0.2, BOARD)
    for x, y, r in ((-20.5, -11.5, 1.3), (-17.8, -12.4, 0.9)):       # what they found
        b.lathe((x, y, 0.4), [(r * 0.6, 0), (r, r * 0.9), (r * 0.55, r * 1.9), (r * 0.75, r * 2.3)], CLAY, 9, pattern=3)
    for s in (-1, 1):                                               # a sail against the sun
        b.wood((-33 + (s + 1) * 9, 13.5, 0), (-33 + (s + 1) * 9, 13.8, 18.5), 0.34, BAMBOO)
        b.wood((-33 + (s + 1) * 9, 5.0, 3), (-33 + (s + 1) * 9, 5.0, 15.0), 0.30, BAMBOO)
    t, u = np.meshgrid(many(0, 1, 6), many(0, 1, 7), indexing="ij")
    b.surface(np.stack([-34 + 20 * u, 14.4 - 10.4 * t, 18.6 - 3.8 * t - 2.6 * np.sin(math.pi * u) * np.sin(math.pi * np.clip(t, 0.1, 0.9))], 2), np.where((np.arange(7) % 2 == 0)[None, :, None], (0.86, 0.76, 0.54), (0.80, 0.42, 0.10)) * np.ones((6, 7, 3)), pattern=4, shade=np.full(t.shape, 1.0))
    b.boxed((-24, 12.0, 3.0), 3.4, turn=0.1)
    b.broad((35, -6, 0.3), 6, GREENS[1], 7)
    b.bush((34, 9, 1), 4.0, GREENS[0], 28)
    b.tufts(36, 40, 18.4, 3.0, ring=0.93)


def stargazers(b):
    """A round old tower with a dome and a window for the stars, on a broad terrace"""
    g = b.rng
    b.patch(33, 19.5, MOSSY, 0.4, n=28)
    b.block((0, 3, 0), (56, 29, 4.2), 0, STONE, taper=0.97)
    b.block((0, 3, 4.2), (56.5, 29.5, 1.2), 0, PALE, bottom=True)
    b.block((0, 4, 5.4), (36, 23, 4.2), 0, STONE, taper=0.96)
    b.block((0, 4, 9.6), (36.4, 23.4, 1.1), 0, PALE, bottom=True)
    for k in range(6):                                              # two stairs, one above the other
        b.block((3, -14.6 + 0.55 * k, 0.9 * k), (13, 7.0, 0.92), 0, PALE)
        b.block((3, -8.4 + 0.45 * k, 5.4 + 0.88 * k), (9, 3.6, 0.9), 0, PALE)
    for s in (-1, 1):
        b.block((3 + s * 7.6, -14.4, 0), (2.4, 5.4, 6.6), 0, TEAL)
        b.lathe((3 + s * 7.6, -14.4, 6.6), [(0.6, 0), (1.6, 0.9), (1.7, 1.5), (1.2, 1.4)], CLAY, 8, pattern=3)
        b.clump((3 + s * 7.6, -14.4, 8.6), 1.7, GREENS[1], 18, 1.3)
    at = (3, 5, 10.7)
    b.lathe(at, [(10.6, 0), (10.6, 1.2), (9.4, 1.5), (9.0, 15.0), (10.4, 15.6), (10.4, 17.4)], PALE, 20, smooth=False, pattern=39, id=3)
    b.lathe((3, 5, 13.6), [(9.55, 0), (9.5, 1.5)], RED, 20, pattern=39, id=3)
    b.lathe((3, 5, 23.0), [(9.25, 0), (9.2, 1.0)], TEAL, 20, pattern=39, id=3)
    b.lathe((3, 5, 28.1), [(10.0, 0), (9.9, 2.6), (8.2, 6.6), (5.0, 9.6), (0, 11.2)], (0.30, 0.42, 0.33), 20, pattern=39, id=3)
    b.lathe((3, 5, 38.8), [(1.0, 0), (1.4, 0.9), (0.5, 1.7), (0, 4.0)], GOLD, 8, rough=0.35, metal=1.0)
    with b.put((3, 5, 29.5), 0.38, 1, -0.60):                       # the slit with the telescope
        b.box((0, -8.4, -3.6), (3.6, 3.0, 7.0), (0.02, 0.02, 0.025), bottom=True)
        for s in (-1, 1):
            b.box((s * 2.2, -8.5, -4.2), (0.9, 3.4, 8.2), OCHRE, pattern=39, id=3, bottom=True)
        b.tube([(0, -7, 0), (0, -12, 0), (0, -12.1, 0), (0, -16.2, 0), (0, -16.3, 0), (0, -17.2, 0)], (0.95, 0.95, 1.25, 1.25, 1.55, 1.55), (0.80, 0.50, 0.16), 10, rough=0.3, metal=1.0)
        b.fan((0, -17.22, 0), (0, -1, 0), 1.4, (0.08, 0.16, 0.20), 10, pattern=0, rough=0.05, coat=1.0)
    for a, z in ((-1.9, 18), (-1.15, 20.5), (-2.5, 21.0), (-0.5, 18.5)):
        x, y = 3 + 9.2 * math.cos(a), 5 + 9.2 * math.sin(a)
        b.box((x, y, z), (0.8, 2.2, 3.0), (0.02, 0.018, 0.014), a, bottom=True)
        b.box((x, y, z + 3.0), (1.2, 3.2, 0.7), OCHRE, a, bottom=True, pattern=39, id=3)
    with b.put((3, 5, 10.7)):
        b.box((0, -9.8, 0), (3.6, 1.0, 6.4), (0.02, 0.016, 0.012))
        for s in (-1, 1):
            b.block((s * 2.4, -10.2, 0), (1.3, 1.6, 6.8), 0, TEAL)
        b.block((0, -10.2, 6.8), (7.4, 2.0, 1.3), 0, RED, bottom=True)
    for x in (-24, -15, 17, 26):                                    # stones with signs along the edge
        b.block((x, -10.2, 5.4), (2.6, 2.0, 4.6 + (x % 3)), 0.1, STONE, taper=0.86)
        b.fan((x, -11.22, 8.0), (0, -1, 0.05), 0.8, (OCHRE, TEAL)[x > 0], 9)
    b.tree((-21, 9, 5.0), 24, 9.0, GREENS[3], 6, (-2, 0))
    for x, y, z, r in ((22, 0, 6.4, 2.8), (-27, -6, 6.0, 2.4), (16.5, -5.5, 11.0, 2.0), (9.5, 0.5, 29.5, 2.2), (-5, 2, 29.8, 2.4)):
        b.clump((x, y, z), r, GREENS[g.integers(5)], 24, 1.7, 0.6)
    for x, y, z, l in ((-4.4, -1.6, 27.0, 11), (10.8, -1.0, 27.0, 8), (-24, -12.0, 5.2, 4), (20, -12.0, 5.2, 4), (-9, -7.8, 10.5, 5)):
        b.ivy((x, y, z), l, size=1.8)
    b.person((-8.5, -9.6, 5.4), 0.3, (0.84, 0.76, 0.54), arms=((0.4, -0.5, 0.9), (-0.4, 0, -0.9)))
    b.broad((29, -11, 0.3), 6.0, GREENS[1], 6)
    b.fern((-13, -14.5, 0.3), 5.0, GREENS[1], 7)
    b.tufts(30, 32, 18.6, 3.0, ring=0.8)


def rope_bridge(b):
    """Two towers of rock with a hanging bridge high between them, a stream far below"""
    g = b.rng
    b.patch(47, 15, MOSSY, 0.5, n=26)
    tops = []
    for x, h, r, sx in ((-31, 34, 11.0, 1), (32, 28, 10.0, -1)):
        a, t = np.meshgrid(many(0, TAU, 19), many(0, 1, 9), indexing="ij")
        k = r * (1.22 - 0.42 * t + 0.10 * np.sin(a * 3 + t * 5) + 0.07 * np.sin(a * 7 - t * 9) - 0.10 * (np.floor(t * 4 + 0.3 * np.sin(a * 2)) % 2) * (t < 0.95))
        k = np.where(t > 0.99, k * 1.10, k)
        b.surface(np.stack([x + k * np.cos(a), 2 + k * 0.95 * np.sin(a), h * t], 2), (0.44, 0.36, 0.25), out=(x, 2, h / 2), pattern=39, id=5, rough=0.95, shade=0.55 + 0.45 * t)
        b.patch(r * 1.0, r * 0.95, LAWN, 0, (x, 2), kind=21, n=14, up=np.array((1.6, 1.3, 0.6, 0.0, -1.0)) + h)
        for i in range(2):
            e = 3.6 + i * 1.9
            b.clump((x + r * 0.85 * math.cos(e), 2 + r * 0.8 * math.sin(e), h * g.uniform(0.25, 0.95)), g.uniform(2.0, 3.0), GREENS[g.integers(5)], 20, 2.0, 0.7)
        for i in range(3):
            e = -math.pi / 2 + (i - 1.0) * 0.7
            b.ivy((x + r * 0.93 * math.cos(e), 2 + r * 0.95 * math.sin(e), h + 0.4), g.uniform(8, 18), size=1.9)
        for i in range(4):
            e = g.uniform(math.pi, TAU)
            b.rock((x + r * 1.45 * math.cos(e), 2 + r * 1.25 * math.sin(e), 0.8), g.uniform(1.6, 3.2), n=5)
    b.tree((-37, 5, 34), 20, 9.0, GREENS[0], 5, (-1, 0), 0.55, 22)
    b.small_palm((38, 5, 28), 21, 9.0, GREENS[1], (3, 0), 9)
    b.gable((31.5, 4, 34), 8.5, 7.0, 5.5, THATCH, 1.0)              # a shelter on the lower one
    for s in (-1, 1):
        for t in (-1, 1):
            b.wood((31.5 + s * 4, 4 + t * 3, 28.6), (31.5 + s * 4, 4 + t * 3, 34.4), 0.32)
    A, B = np.array((-22.5, 0, 34.6)), np.array((23.0, 0, 28.6))
    way = lambda t: A + (B - A) * t - np.array((0, 0, 26.0)) * t * (1 - t)
    for i in range(27):
        if i in (9, 18):
            continue
        p, k = way((i + 0.5) / 27), way((i + 0.6) / 27) - way((i + 0.4) / 27)
        with b.put(tuple(p), 0, 1, 0, -math.atan2(k[2], k[0])):
            b.box((0, 0, -0.2), (1.25, 4.4, 0.35), np.asarray(BOARD) * g.uniform(0.7, 1.5), g.uniform(-0.06, 0.06), pattern=3)
    W = np.array([way(t) for t in many(0, 1, 11)])
    for s in (-1, 1):
        b.tube(W + (0, s * 2.2, -0.2), 0.24, ROPE, 3)
        b.tube(W + (0, s * 2.2, 3.4), 0.26, ROPE, 3)
        for p in W[1:-1]:
            b.bar(p + (0, s * 2.2, -0.2), p + (0, s * 2.2, 3.4), 0.11, ROPE, 3)
        for p in (A, B):
            b.bar(p + (0, s * 2.4, -2), p + (0, s * 2.4, 5.6), 0.65, BARK, 7, pattern=39, id=4)
            b.ball(p + (0, s * 2.4, 6.0), 0.95, OCHRE, 5, pattern=39, id=3)
    b.person(tuple(way(0.40)), 1.7, (0.84, 0.28, 0.05), (0.10, 0.16, 0.28), arms=((0.8, 0, 0.35), (-0.8, 0, 0.35)))
    t, u = np.meshgrid(many(0, 1, 12), many(-1, 1, 7), indexing="ij")
    b.surface(np.stack([3.0 * np.sin(t * 4) + 6.0 * u, -12.4 + 25 * t, 0.95 - 0.3 * np.abs(2 * t - 1) ** 6], 2), (0.03, 0.15, 0.13), along=180 + 40 * t, across=(u + 1) * 50, pattern=38, rough=0.1, shade=np.full(t.shape, 1.0))
    for i in range(14):
        k = i / 13
        b.rock((3.0 * math.sin(k * 4) + (6.6 if i % 2 else -6.6), -11.6 + 23 * k, 0.8), g.uniform(0.9, 1.9), n=4)
    for x in (-3.6, -1.0, 1.8, 4.4):                                 # where the water goes under the stones
        b.rock((x, -12.6, 0.6), 1.5, n=5)
    b.fern((-12.5, -7, 0.3), 6.0, GREENS[1], 8)
    b.broad((14.5, -5.5, 0.3), 7.0, GREENS[3], 5)
    b.tufts(26, 46, 14.5, 3.2, ring=0.4)


def colossus(b):
    """A huge sitting guardian of stone; moss on its knees, a bird's nest on its head"""
    b.patch(29, 19.5, MOSSY, 0.5, n=26)
    S, L = (0.52, 0.33, 0.19), (0.72, 0.60, 0.42)
    b.block((0, 4, 0), (42, 28, 3.4), 0, DARK, taper=0.97)
    b.block((0, 4, 3.4), (39, 26, 1.2), 0, PALE)
    b.block((0, 12.5, 4.6), (33, 7, 36), 0, (0.17, 0.18, 0.17), taper=0.92)      # the seat with its back
    b.block((0, 5.0, 4.6), (29, 15, 11.0), 0, (0.17, 0.18, 0.17))
    for k in range(5):
        b.block((-11.2 + 5.6 * k, -2.65, 6.8), (3.6, 0.6, 5.6), 0, (TEAL, OCHRE, RED)[k % 3], bottom=True)
    for s in (-1, 1):
        b.block((s * 6.2, -5.2, 4.6), (7.2, 7.0, 13.4), 0, S, taper=0.90)                             # legs
        b.block((s * 6.2, -8.6, 4.6), (7.8, 7.6, 2.8), 0, L)
        for k in range(4):
            b.block((s * 6.2 - 2.7 + 1.8 * k, -12.2, 4.6), (1.5, 1.2, 1.7), 0, L)
        b.block((s * 6.3, 0.2, 15.4), (7.8, 17.5, 6.0), 0, L, bottom=True)
        b.block((s * 12.6, 4.6, 21.0), (4.8, 6.6, 14.6), 0, S, bottom=True)                           # arms
        b.block((s * 11.2, -1.2, 21.0), (5.0, 13.6, 4.6), 0, S, bottom=True)
        b.block((s * 9.4, -8.0, 21.2), (6.4, 4.6, 2.8), 0, L, bottom=True)
        b.block((s * 12.4, 4.6, 34.8), (7.0, 8.4, 2.6), 0, OCHRE, bottom=True)
        b.block((s * 12.2, -1.6, 25.6 - 3.0), (5.5, 2.2, 3.2), 0, TEAL, bottom=True)
    b.block((0, 5.2, 18), (16.0, 10, 18.6), 0, S, taper=1.18)       # body and its breastplate
    b.block((0, -0.35, 26.5), (10.5, 1.2, 7.2), 0, OCHRE, bottom=True)
    b.bar((0, -0.8, 30.1), (0, -1.5, 30.1), 2.4, RED, 12, pattern=39, id=3)
    b.fan((0, -1.52, 30.1), (0, -1, 0), 1.6, (0.04, 0.32, 0.30), 12)
    b.block((0, 5, 36.5), (9, 7, 2.4), 0, S, bottom=True)
    b.head((0, 4.4, 38.2), FRONT, 18.5, 0.36, color=L)
    for x, y, z, r in ((-6, -4.5, 21.8, 2.6), (12, 2, 37.6, 2.8), (-13, 6, 37.4, 2.2), (17, -5, 4.8, 3.0), (-17.5, -4, 4.8, 3.2), (3, 6, 56.6, 3.0), (-3, 4, 56.6, 2.6)):
        b.clump((x, y, z), r, GREENS[b.rng.integers(5)], 24, 1.7, 0.5)
    for x, y, z, l in ((-14.6, 0.5, 36.8, 13), (14.6, 1.0, 36.8, 10), (8.4, -8.8, 21.0, 8), (-4.6, -8.8, 20.6, 7), (6.8, -4.6, 52, 12)):
        b.ivy((x, y, z), l, size=1.9)
    b.parrot((-9.6, -8.4, 25.2), -1.2, 6.5, FEATHERS[0])
    b.person((-1.5, -15.2, 0.6), 3.0, (0.86, 0.58, 0.10), arms=((0.5, -0.3, 0.9), (-0.4, 0, -0.9)))
    for x in (-22.5, 22.5):
        b.lathe((x, -11, 0.5), [(1.6, 0), (1.2, 4.0), (2.6, 5.4), (2.8, 6.2), (2.0, 6.0)], STONE, 9, pattern=39, id=3)
        b.lathe((x, -11, 6.4), [(1.8, 0), (1.5, 1.0), (0.5, 2.8), (0, 4.2)], (2.4, 0.80, 0.08), 7, pattern=255)
    b.fern((24, 4, 0.3), 6.5, GREENS[1], 8)
    b.broad((-24.5, 3, 0.3), 7.5, GREENS[3], 6)
    b.tufts(26, 28, 18.5, 3.0, ring=0.7)


def old_plane(b):
    """LOW: a small red plane that came down long ago; flowers grow out of it"""
    b.patch(44, 19, LAWN, 0.5, n=32, kind=21, wild=0.10)
    R, W, D = (0.66, 0.09, 0.035), (0.86, 0.80, 0.64), (0.05, 0.05, 0.05)
    with b.put((0, 1.5, 5.2), -0.42, 1.0, -0.09, 0.10):
        y = many(-15, 17, 11)
        r = np.array((3.3, 4.2, 4.5, 4.5, 4.4, 4.0, 3.4, 2.7, 2.0, 1.3, 0.5))
        b.tube(np.stack([0 * y, y, 0.09 * np.maximum(y, 0)], 1), r, np.array([W if i in (2, 7) else R for i in range(11)]), 12, rough=0.45, coat=0.2, pattern=3)
        b.tube([(0, -15.0, 0), (0, -15.3, 0)], (3.3, 3.3), D, 12)
        b.fan((0, -15.3, 0), (0, -1, 0), 3.3, (0.10, 0.10, 0.10), 12, pattern=0)
        for i in range(7):                                          # the engine
            a = i * TAU / 7
            b.bar((1.2 * math.cos(a), -15.8, 1.2 * math.sin(a)), (3.0 * math.cos(a), -15.8, 3.0 * math.sin(a)), 0.75, (0.36, 0.34, 0.30), 6, metal=1.0, rough=0.5)
        b.tube([(0, -15.3, 0), (0, -17.0, 0), (0, -18.4, 0), (0, -19.0, 0)], (1.5, 1.4, 0.8, 0.05), (0.90, 0.60, 0.10), 9, rough=0.4)
        for a, l in ((0.5, 9.5), (0.5 + math.pi, 7.0)):              # one blade is bent
            d = np.array((math.cos(a), 0, math.sin(a)))
            t = many(0, 1, 6)[:, None]
            m = np.array((0, -17.2, 0)) + d * l * t + np.array((0, (0.6 if l > 8 else 3.2), 0)) * t ** 2
            s = np.cross(d, (0, 1, 0)) * 0.95 * np.sin(math.pi * np.clip(0.18 + 0.72 * t, 0, 1))
            b.surface(np.stack([m - s, m + s + (0, 0.35, 0)], 1), np.where((np.arange(6) > 4)[:, None, None], (0.92, 0.66, 0.10), (0.20, 0.12, 0.06)) * np.ones((6, 2, 3)), out=(0, 9, 0), pattern=3)
        for z, l0, l1, y0 in ((-1.6, -25, 27, -7.5), (8.0, -26, 17, -8.5)):                             # two storeys of wings, one is broken
            t, u = np.meshgrid(many(l0, l1, 11), many(0, 1, 6), indexing="ij")
            e = np.clip((np.maximum(-t + l0 + 3, t - l1 + 3)) / 3, 0, 1) * 1.8
            Y = y0 + e + (8.6 - 2 * e) * u
            for sgn in (1, -1):
                Z = z + 0.02 * np.abs(t) + sgn * 0.55 * np.sin(math.pi * u ** 0.7)
                b.surface(np.stack([t, Y, Z], 2), np.where((np.abs(np.abs(t) - 20) < 2.8)[..., None], W, R), out=(0, y0 + 4, z), rough=0.5, coat=0.15, pattern=3, shade=np.full(t.shape, 0.95 if sgn > 0 else 0.6))
        for x in (-19, -11, 11):
            for dy in (-5.8, -1.4):
                b.bar((x, dy - 0.4, -1.2), (x, dy - 0.8, 8.2), 0.32, BOARD, 5, pattern=3)
            b.bar((x, -6.0, -1.2), (x + 0.1, -2.2, 8.2), 0.08, IRON, 3)
        for s in (-1, 1):
            b.bar((s * 2.6, -5, 3.4), (s * 4.0, -5.4, 8.1), 0.30, BOARD, 5, pattern=3)
            b.bar((s * 2.2, -9, -3.2), (s * 4.4, -10, -5.4), 0.35, IRON, 5)
        b.lathe((0, 2.5, 3.6), [(2.1, 0), (2.3, 0.9), (1.7, 0.95), (1.6, 0.1)], (0.25, 0.12, 0.05), 11)
        b.quad([(-1.8, 0.0, 4.2), (1.8, 0.0, 4.2), (1.4, 0.8, 6.0), (-1.4, 0.8, 6.0)], (0.12, 0.20, 0.22), rough=0.05, coat=1.0)
        b.quad([(-8.0, 14.0, 1.6), (8.0, 14.0, 1.6), (6.5, 18.6, 1.8), (-6.5, 18.6, 1.8)], W, pattern=3)
        V = [(0, 12.6, 2.2), (0, 18.8, 1.8), (0, 19.4, 8.8), (0, 16.6, 9.2)]
        b.quad(np.array(V) + (0.15, 0, 0), R, pattern=3)
        b.quad(np.array(V)[::-1] - (0.15, 0, 0), R, pattern=3)
        b.clump((0, 2.6, 5.2), 2.0, GREENS[3], 20, 1.5, 0.6)
        for x, y_, h, c in ((0.6, 2.2, 5.0, (0.94, 0.66, 0.06)), (-0.8, 3.0, 4.2, (0.92, 0.86, 0.70))):
            b.flower((x, y_, 5.2), h * 0.6, 1.4, c)
    for x, y, r in ((-17, -10, 3.0), (11, -13.5, 2.6), (27, 3, 3.8), (-31, 6, 4.2), (4, 13, 4.0)):
        b.bush((x, y, 0.3), r, GREENS[b.rng.integers(5)], 28)
    b.fern((-27, -7, 0.4), 6.5, GREENS[1], 9)
    b.broad((33, -6, 0.4), 8, GREENS[3], 7)
    b.rock((3.5, -12.0, 1.0), 2.8, n=8)
    b.person((20, -11, 0.5), 0.9 + math.pi, (0.80, 0.70, 0.46), arms=((0.6, -0.3, 0.7), (-0.5, 0, -0.9)))
    b.person((-9.5, -14, 0.5), 2.4, (0.10, 0.34, 0.34), hat=None, skin=2, h=4.0)
    b.tufts(60, 42.5, 18, 3.4, ring=0.4)


def balloon(b):
    """A balloon on its ropes, ready to look over the trees"""
    b.patch(21, 17, LAWN, 0.5, n=26, kind=21)
    q = np.array([(2.6, 17.5), (6.2, 22.0), (10.6, 28.0), (13.8, 34.5), (14.9, 41.0), (13.9, 47.5), (10.8, 53.0), (6.0, 56.8), (0.01, 58.4)])
    a = many(0, TAU, 49)
    rib = 1 - 0.045 * np.abs(np.cos(a * 6)) ** 6
    P_ = np.stack([np.outer(q[:, 0], np.cos(a) * rib), np.outer(q[:, 0], np.sin(a) * rib), np.repeat(q[:, 1][:, None], 49, 1)], 2)
    for k in range(12):                                             # strips of cloth, broad and narrow, with a band of zigzag
        i = slice(4 * k, 4 * k + 5)
        c = ((0.80, 0.15, 0.03), (0.90, 0.80, 0.56), (0.90, 0.47, 0.04))[k % 3]
        b.surface(P_[:, i], c, out=(0, 0, 38), pattern=4, rough=0.7, shade=np.clip(0.55 + 0.45 * (P_[:, i, 2] - 17) / 36, 0, 1))
        if k % 2 == 0:                                              # a belt of squares
            b.surface(P_[3:5, i] * (1.012, 1.012, 1), (0.05, 0.30, 0.32), out=(0, 0, 38), pattern=4, rough=0.7, shade=np.full((2, 5), 0.95))
        else:
            b.surface(P_[4:6, i] * (1.012, 1.012, 1), (0.05, 0.30, 0.32), out=(0, 0, 38), pattern=4, rough=0.7, shade=np.full((2, 5), 1.0))
    b.lathe((0, 0, 17.0), [(2.5, 0), (2.7, 0.7)], (0.25, 0.12, 0.05), 12)
    b.box((0, 0, 7.0), (6.0, 6.0, 4.6), STRAW, taper=1.10, pattern=33, id=1, bottom=True)
    for s in (-1, 1):
        b.bar((-3.4, s * 3.3, 11.7), (3.4, s * 3.3, 11.7), 0.45, (0.40, 0.19, 0.07), 6, pattern=3)
        b.bar((s * 3.3, -3.4, 11.7), (s * 3.3, 3.4, 11.7), 0.45, (0.40, 0.19, 0.07), 6, pattern=3)
        for t in (-1, 1):
            b.bar((s * 3.2, t * 3.2, 11.7), (s * 1.9, t * 1.9, 17.4), 0.14, ROPE, 3)
            b.bar((s * 5.4, t * 3.6, 0), (s * 3.0, t * 2.8, 7.0), 0.5, BARK, 5, pattern=3)              # the wooden stand
            b.bar((s * 3.2, t * 3.2, 11.0), (s * 14.5, t * 11.0, 0.8), 0.15, ROPE, 3)
            b.wood((s * 14.5, t * 11.0, 0), (s * 15.0, t * 11.3, 2.2), 0.35)
            b.ball((s * 3.9, t * 1.6, 9.0), 0.95, (0.56, 0.42, 0.22), 7, squash=1.3, pattern=4)
    b.box((0, 0, 6.2), (8.0, 7.4, 0.8), BOARD, pattern=3, bottom=True)
    b.lathe((0, 0, 14.0), [(0.7, 0), (0.6, 1.0), (0, 3.2)], (2.4, 0.9, 0.12), 7, pattern=255)
    b.person((0.8, -1.0, 8.4), 0.1, (0.10, 0.32, 0.40), arms=((0.6, -0.2, 0.9), (-0.5, -0.3, -0.6)))
    b.ladder((1.0, -7.4, 0), (0.6, -3.8, 6.8), 2.4, 1.4, 0.2, BOARD)
    b.person((-8.5, -8.0, 0.5), 2.2, (0.80, 0.70, 0.46), arms=((0.7, -0.2, 0.8), (-0.6, -0.2, 0.7)))
    b.boxed((8.5, -9.0, 0.5), 3.0, turn=0.4)
    b.bush((-17, 3, 0.3), 3.4, GREENS[1], 26)
    b.fern((16, 5, 0.3), 5.6, GREENS[1], 8)
    b.tufts(34, 20, 16, 3.0, ring=0.55)


def garden(b):
    """LOW: rows of fruit and vegetables, a scarecrow, a hut for the tools"""
    b.patch(41, 18, (0.34, 0.22, 0.10), 0.5, n=32, wild=0.07, kind=33)
    g = b.rng
    for r, y in enumerate((-11.5, -6.0, -0.5, 5.0)):
        x0, x1 = -30 + 2 * (r % 2), 13
        b.tube([(x, y, 0.35) for x in many(x0 - 1.5, x1 + 1.5, 6)], (0.3, 1.5, 1.5, 1.5, 1.5, 0.3), (0.14, 0.08, 0.035), 6, pattern=33, id=0)
        for x in many(x0, x1, 10):
            if r == 0:                                              # pumpkins
                b.ball((x, y - 0.2, 2.0), g.uniform(1.3, 1.9), (0.90, 0.36, 0.03), 7, squash=0.78, rough=0.5)
                b.leaves([(x, y, 2.4)] * 2, [(1, -0.5, 0.5), (-1, 0.3, 0.6)], [(0, 0, 1)] * 2, 2.4, 1.8, GREENS[1], 1.0)
            elif r == 1:                                            # cabbages
                e = np.arange(8) * 2.4
                D = np.stack([np.cos(e), np.sin(e), 0.5 + 0.15 * np.arange(8)], 1)
                b.leaves(np.tile((x, y, 1.6), (8, 1)), D, -D * 0.5 + (0, 0, 1), 2.4, 2.2, np.array((0.24, 0.42, 0.12)) * g.uniform(0.8, 1.2), 1.0, -0.1)
            elif r == 2:                                            # corn
                h = g.uniform(8, 10.5)
                b.bar((x, y, 1), (x, y, h), 0.22, GREENS[3], 4)
                e = np.arange(6) * 2.6 + x
                b.leaves(np.stack([np.full(6, x), np.full(6, y), many(2.5, h - 1.5, 6)], 1), np.stack([np.cos(e), np.sin(e), 0.9 + 0 * e], 1), np.tile((0, -0.3, 1), (6, 1)), 4.0, 0.8, GREENS[1], 0.95, 0.5)
                b.ball((x + 0.5, y - 0.4, h * 0.62), 0.55, (0.94, 0.68, 0.08), 5, squash=2.0)
            elif x < 2:                                             # beans on canes
                b.wood((x - 1.4, y, 0.5), (x, y, 12), 0.15, STRAW, 3)
                b.wood((x + 1.4, y, 0.5), (x, y, 12), 0.15, STRAW, 3)
                b.ivy((x, y - 0.3, 12), 10.5, size=2.0)
    with b.put((-9, 1.8, 0.5), 0.1, 1.55):                          # the scarecrow
        b.wood((0, 0, 0), (0, 0, 7.5), 0.22)
        b.wood((-3.4, 0, 5.4), (3.4, 0, 5.6), 0.18)
        b.box((0, 0, 3.0), (2.6, 1.0, 2.9), (0.10, 0.28, 0.42), pattern=4, bottom=True)
        for s in (-1, 1):
            b.box((s * 2.0, 0, 4.8), (2.4, 0.8, 1.1), (0.10, 0.28, 0.42), pattern=4, bottom=True)
            b.leaves([(s * 3.1, 0, 5.4)] * 4, [(s, 0, k) for k in (-0.6, -0.1, 0.3, 0.8)], [(0, -1, 0)] * 4, 1.1, 0.4, STRAW, 1.0, 0)
            b.ball((s * 0.35, -0.8, 7.4), 0.14, (0.02, 0.02, 0.02), 4)
        b.ball((0, 0, 7.2), 0.95, (0.80, 0.66, 0.40), 8, pattern=4)
        b.lathe((0, 0, 7.8), [(1.8, 0), (0.95, 0.2), (0.7, 1.3), (0, 1.6)], (0.52, 0.20, 0.06), 9)
    b.parrot((-4.6, 1.8, 11.2), -1.3, 5.0, FEATHERS[1])
    hut(b, (27.5, 3, 0.5), 6.0, 7.2, 10.5, STRAW, 0.15, THATCH, 9)
    for i, y in enumerate((-11.5, -14.0)):
        b.lathe((20.5 + 3.4 * i, y, 0.4), [(1.3, 0), (1.9, 1.3), (1.75, 2.6)], STRAW, 9, pattern=3)
        for k in range(5):
            e = k * 1.3
            b.ball((20.5 + 3.4 * i + 0.9 * math.cos(e), y + 0.9 * math.sin(e), 3.1), 0.75, ((0.76, 0.07, 0.03), (0.92, 0.66, 0.06))[i], 6, rough=0.4)
    b.person((17.5, -8.0, 0.5), -0.9, (0.86, 0.52, 0.08), arms=((0.4, -0.8, 0.2), (-0.4, -0.8, 0.0)))
    b.bar((16.4, -8.8, 0.6), (17.2, -9.2, 7.4), 0.16, STRAW, 4)
    for x in many(-38, 38, 14):                                     # a low fence, open at the hut
        if abs(x - 20) > 5:
            y = -17.2 * math.sqrt(1 - (x / 41) ** 2) * 0.92
            b.wood((x, y, 0), (x, y, 4.0), 0.34)
            x2 = x + 76 / 13
            if x2 < 38.5 and abs(x2 - 20) > 5:
                y2 = -17.2 * math.sqrt(max(1 - (x2 / 41) ** 2, 0)) * 0.92
                for z in (1.8, 3.2):
                    b.bar((x, y, z), (x2, y2, z), 0.22, BARK, 4, pattern=3)
    b.broad((-34, 8, 0.3), 11, GREENS[3], 7)
    b.small_palm((13.5, 12, 0.3), 21, 9.0, GREENS[1], (0, 0), 8)
    b.tufts(26, 40, 17.4, 3.0, ring=0.93)


ROW0 = [("mushrooms", mushrooms), ("frog", frog), ("golden idol", idol), ("flower", hibiscus), ("stones", cairn), ("snail", snail), ("butterfly", butterfly), ("old pot", pot), ("compass and map", compass), ("bananas", bananas), ("lantern", lantern),
        ("treasure chest", chest), ("pineapple", pineapple), ("beetle", beetle), ("explorer's hat", helmet), ("gecko", gecko)]
ROW1 = [("ferns and flowers", ferns, 0.93), ("fisherman's landing", landing), ("mossy long face", moon_face), ("totem", totem, 0.92), ("fallen log", fallen_log), ("open car", off_road), ("canoe", canoe), ("monkeys on a swing", monkeys), ("giant flowers", giants, 0.90), ("broken columns", columns),
        ("bridge over a creek", creek), ("drums and fire", drums), ("fruit stall", stall), ("spring with a face", spring), ("hammock", hammock), ("parrot tree", parrots), ("old tortoise", tortoise), ("young elephant", elephant), ("signpost", signpost)]
ROW2 = [("temple", temple), ("lotus pond", lotus), ("tree houses", tree_houses), ("flower glade", glade, 0.93), ("gate with roots", root_gate), ("explorers' camp", camp), ("waterfall", falls, 0.93), ("dig", dig), ("giant tree", giant_tree), ("village on poles", stilt_village, 0.94),
        ("balloon", balloon), ("old plane", old_plane), ("star tower", stargazers), ("bamboo grove", bamboo), ("rope bridge", rope_bridge), ("fruit garden", garden), ("stone colossus", colossus)]


def pieces(night=False):
    out = []
    for ring, row in enumerate((ROW0, ROW1, ROW2)):
        for k, (name, make, *big) in enumerate(row):
            b = Close(100 * ring + k + 7)
            with b.put(big=big[0] if big else 1.0):
                make(b)
            out.append(dict(name=name, ring=ring, b=b, lamps=[]))
    return out
