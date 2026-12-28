"""Ruins in the jungle: overgrown stepped pyramids, carved heads, a waterfall with a stream and a rope bridge, giant trees, birds.

Patterns: 38 = water (id 0 to 100: a stream, from bank to bank; 110 to 210: falling water, from side to side; pos.w = how far along),
39 = what grows and what is old: id 1 leaves, 2 stone blocks with moss, 3 carved stone with moss, 4 bark, 5 rock of the cliff, 6 a forest far away"""
import math

import numpy as np

from build3d import Builder

TAU = 2 * math.pi
STONE, PALE, DARK = (0.43, 0.38, 0.28), (0.52, 0.46, 0.34), (0.24, 0.22, 0.17)
RED, TEAL, OCHRE = (0.50, 0.12, 0.06), (0.07, 0.34, 0.33), (0.62, 0.38, 0.08)                     # what is left of the old paint
GREENS = [(0.060, 0.190, 0.020), (0.095, 0.240, 0.022), (0.035, 0.150, 0.035), (0.150, 0.270, 0.025), (0.045, 0.180, 0.060)]
WOOD, ROPE = (0.21, 0.13, 0.07), (0.42, 0.31, 0.16)
LONG = 2500.0                                                       # pos.w = way along the water / LONG


def polar(a, d):
    return np.array((d * math.cos(math.radians(a)), d * math.sin(math.radians(a))))


def step(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Jungle(Builder):
    def add(self, P, N, I, color, **k):
        """As in Builder, but the numbers of leaves are a little rounder: the file becomes much smaller"""
        super().add(P, N, I, color, **k)
        a = self.v[-1]
        if k.get("pattern") == 39 and k.get("id") in (1, 4, 5, 6):
            a["normal"][:, :3] = np.clip(np.round(a["normal"][:, :3] / 16.0) * 16, -127, 127)
            a["color"][:, :3] = np.round(a["color"][:, :3] / 8.0) * 8
            a["light"][:, :3] = np.round(a["light"][:, :3] * 32) / 32
            if k["id"] != 5:
                a["pos"][:, :3] = np.clip(np.round(a["pos"][:, :3] / 4.0) * 4, -32764, 32764)

    def surface(self, P, color, out=None, along=None, across=None, shade=None, **k):
        """A bent sheet of (m, n, 3) places. out = a place inside of it (its normals look away from there), None = they look up"""
        m, n = P.shape[:2]
        N = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)).reshape(-1, 3)
        Q = P.reshape(-1, 3)
        side = N[:, 2] if out is None else np.sum(N * (Q - np.asarray(out)), 1)
        if np.median(np.sign(side)) < 0:
            N = -N
        g = np.arange(m * n).reshape(m, n)[:-1, :-1].ravel()
        c = np.asarray(color, float)
        self.add(Q, N, np.concatenate([np.stack([g, g + 1, g + n + 1], 1), np.stack([g, g + n + 1, g + n], 1)]), c.reshape(-1, 3) if c.ndim > 1 else c, shade=None if shade is None else np.asarray(shade).ravel(), **k)
        if along is not None:
            self.v[-1]["pos"][:, 3] = np.round(np.clip(np.ravel(along) / LONG, -1, 1) * 32767)
        if across is not None:
            self.v[-1]["stuff"][:, 3] = np.round(np.ravel(across))

    def leaves(self, P, D, N, long, wide, color, shade=1.0, droop=0.25, blade=False):
        """Many leaves at once: P where they grow, D where they point, N the direction for their light, long and wide: one for each"""
        P, D, N = (np.asarray(q, float) for q in (P, D, N))
        m = len(P)
        D = D / (np.linalg.norm(D, axis=1)[:, None] + 1e-9)
        S = np.cross(D, N)
        S /= np.linalg.norm(S, axis=1)[:, None] + 1e-9
        long, wide = (np.broadcast_to(q, m)[:, None] for q in (long, wide))
        down, g = np.array((0, 0, 1.0)) * long * droop, np.arange(m)[:, None]
        if blade:                                                   # only three corners: grass, ferns, what is far away
            c, V, I = 3, [P + S * wide * 0.5, P - S * wide * 0.5, P + D * long - down], g * 3 + (0, 1, 2)
        else:
            mid = P + D * long * 0.45 - down * 0.2
            c, V, I = 4, [P, mid + S * wide / 2, P + D * long - down, mid - S * wide / 2], np.concatenate([g * 4 + (0, 1, 2), g * 4 + (0, 2, 3)])
        self.add(np.stack(V, 1).reshape(-1, 3), np.repeat(N, c, 0), I, np.repeat(np.broadcast_to(color, (m, 3)), c, 0), rough=0.55, pattern=39, id=1, shade=np.repeat(np.broadcast_to(shade, m), c))

    def clump(self, at, r, color, count=60, size=None, squash=0.75, blade=False):
        """A ball of leaves: a dark uneven middle and single leaves around it"""
        g, at, color = self.rng, np.asarray(at, float), np.asarray(color)
        self.ball(at, r * 0.86, color * 0.66, 6 if count < 24 else 8, squash=squash, bumps=0.24, pattern=39, id=7, rough=0.8, shade=0.75)
        n = g.normal(size=(count, 3)) + (0, 0, 0.35)
        n /= np.linalg.norm(n, axis=1)[:, None]
        size = r * 0.42 if size is None else size
        d = np.cross(n, g.normal(size=(count, 3))) + n * 0.30 + (0, 0, -0.35)
        self.leaves(at + n * r * (0.80, 0.80, 0.80 * squash) * g.uniform(0.85, 1.12, (count, 1)), d, n, size * g.uniform(0.7, 1.3, count), size * g.uniform(0.38, 0.6, count),
                    color * g.uniform(0.7, 1.5, (count, 1)) * (1, 1, 0.9), 0.55 + 0.45 * np.clip(0.5 + 0.7 * n[:, 2], 0, 1), blade=blade)

    def frond(self, at, a, long, rise, fall, wide, color, pairs=9):
        """A feathered leaf (fern, palm) that grows into the direction a and bends down"""
        t = np.linspace(0.10, 1.0, pairs)
        d, s = np.array((math.cos(a), math.sin(a), 0)), np.array((-math.sin(a), math.cos(a), 0))
        line = lambda q: np.asarray(at, float) + d * long * (q * (1 - 0.18 * q * fall))[:, None] + np.outer(long * (rise * q - fall * q * q), (0, 0, 1))
        w = wide * np.sin(math.pi * np.clip(0.10 + 0.86 * t, 0, 1)) ** 0.7
        P = line(t)
        for sign in (-1, 1):
            D = s * sign + d * 0.62 + (0, 0, -0.30)
            self.leaves(P, np.tile(D, (pairs, 1)), np.tile((d[0] * 0.25 + 0.25 * sign * s[0], d[1] * 0.25 + 0.25 * sign * s[1], 1.0), (pairs, 1)), w, long * 1.25 / pairs, color, 0.95, 0.12, True)
        q = line(np.linspace(0, 1, 5))
        r = long * 0.012 + 0.04
        self.leaves(q[:-1], np.diff(q, axis=0), np.tile((0, 0, 1.0), (4, 1)), np.linalg.norm(np.diff(q, axis=0), axis=1) * 1.05, r * 2.5, np.asarray(color) * 0.6, 0.9, 0, True)

    def fern(self, at, h, color, count=8):
        a0 = self.rng.uniform(0, TAU)
        for i in range(count):
            self.frond(at, a0 + i * TAU / count + self.rng.uniform(-0.25, 0.25), h * self.rng.uniform(1.0, 1.45), self.rng.uniform(0.9, 1.4), self.rng.uniform(0.7, 1.15), h * 0.40, np.asarray(color) * self.rng.uniform(0.8, 1.3), 8)

    def broad(self, at, h, color, count=6):
        """A plant with very big leaves"""
        g, a0 = self.rng, self.rng.uniform(0, TAU)
        for i in range(count):
            a, long, up, w = a0 + i * TAU / count + g.uniform(-0.3, 0.3), h * g.uniform(0.9, 1.3), g.uniform(0.8, 1.5), h * g.uniform(0.17, 0.25)
            d, s, t = np.array((math.cos(a), math.sin(a), 0)), np.array((-math.sin(a), math.cos(a), 0)), np.linspace(0, 1, 7)
            mid = np.asarray(at, float) + d * long * (t * 0.85)[:, None] + np.outer(h * up * (t - 0.62 * t * t) * 1.3, (0, 0, 1))
            half = w * np.sin(math.pi * np.clip(t, 0.0, 1) ** 1.0) ** 0.75 * (t > 0.12) + 0.012 * h
            P = np.stack([mid - s * half[:, None] + np.outer(half * 0.35, (0, 0, 1)), mid, mid + s * half[:, None] + np.outer(half * 0.35, (0, 0, 1))], 1)
            c = np.repeat((np.asarray(color) * g.uniform(0.8, 1.35))[None, None], 7, 0).repeat(3, 1) * np.array((0.85, 1.4, 0.95))[None, :, None]
            self.surface(P, np.clip(c, 0, 1), rough=0.35, pattern=39, id=1, shade=np.full(21, 0.95))

    def vine(self, top, long, color, thick=0.35):
        top, g = np.asarray(top, float), self.rng
        long = min(long, top[2] - 1.5)
        k = max(int(long / 10), 3)
        t = np.linspace(0, 1, k + 1)
        sway = g.uniform(-0.05, 0.05, 2) * long
        P = top + np.stack([sway[0] * np.sin(t * 3), sway[1] * np.sin(t * 2.4), -t * long], 1)
        for a, b in zip(P[::2], np.vstack([P[2::2], P[-1:]])):
            if np.linalg.norm(a - b) > 0.1:
                self.bar(a, b, thick, np.asarray(color) * 0.55, 3, pattern=39, id=4, shade=0.8)
        n = g.normal(size=(k + 1, 3)) * (1, 1, 0.25) + (0, 0, 0.2)
        self.leaves(P, n + (0, 0, -0.8), n, g.uniform(4.5, 8.5, k + 1), g.uniform(2.2, 3.8, k + 1), np.asarray(color) * g.uniform(0.8, 1.6, (k + 1, 1)), 0.85)

    def trunk(self, at, r, h, lean, roots, spread, color=(0.23, 0.17, 0.11)):
        """A big trunk whose roots stand out like walls; gives the middle line back"""
        g = self.rng
        a, z = np.linspace(0, TAU, 8 * roots + 1), np.concatenate([np.linspace(0, 1, 8) ** 1.6 * h * 0.30, np.linspace(0.5, 1, 3) * h])
        phase, big = g.uniform(0, TAU), 0.6 + 0.4 * np.cos(np.arange(roots) * 2.4 + g.uniform(0, 6))
        wave = np.abs(np.cos((a + phase) * roots / 2)) ** 5 * big[np.round((a + phase) * roots / TAU).astype(int) % roots]
        R = r * (1 - 0.45 * z / h)[:, None] * (1 + 0.06 * np.cos(a * 5 + 1)) + spread * (np.exp(-z / (h * 0.075)))[:, None] * wave + 0.25 * r * np.exp(-z / (h * 0.10))[:, None]
        mid = lambda q: np.array((at[0] + lean[0] * (q / h) ** 1.6, at[1] + lean[1] * (q / h) ** 1.6, q))
        M = np.array([mid(q) for q in z])
        P = np.stack([M[:, 0, None] + R * np.cos(a), M[:, 1, None] + R * np.sin(a), np.repeat(z[:, None], len(a), 1)], 2)
        self.surface(P, color, out=(at[0], at[1], h * 0.4), rough=0.9, pattern=39, id=4, shade=np.repeat((0.45 + 0.4 * np.clip(z / 60, 0, 1))[:, None], len(a), 1))
        return mid

    def giant(self, at, h, r, color, clumps=9, leaves=60, vines=7, roots=6):
        g = self.rng
        lean = g.uniform(-0.08, 0.08, 2) * h
        mid = self.trunk((*at, 0), r, h, lean, roots, r * g.uniform(2.0, 2.8))
        for i in range(clumps):                                     # the crown: broad and flat, thick in the middle
            a, q = i * 2.39996 + g.uniform(-0.3, 0.3), math.sqrt((i + 0.6) / clumps)
            d, z = h * 0.40 * q, h * (1.06 - 0.20 * q * q + g.uniform(-0.05, 0.05))
            c = mid(h * 0.9) * (1, 1, 0) + (d * math.cos(a), d * math.sin(a), z)
            if i % 3 == 1 or i < 2:
                root = mid(h * g.uniform(0.60, 0.85))
                knee = (root + c) / 2 + (0, 0, -0.03 * h)
                self.bar(root, knee, r * 0.22, (0.20, 0.15, 0.10), 6, pattern=39, id=4, shade=0.7)
                self.bar(knee, c, r * 0.15, (0.20, 0.15, 0.10), 5, pattern=39, id=4, shade=0.7)
            else:                                                   # the others too, or they float in the air
                root = mid(h * (0.62 + 0.03 * (i % 6)))
                knee = root * 0.45 + c * 0.55 + (0, 0, -0.04 * h)
                self.bar(root, knee, r * 0.17, (0.20, 0.15, 0.10), 4, pattern=39, id=4, shade=0.7)
                self.bar(knee, c, r * 0.12, (0.20, 0.15, 0.10), 4, pattern=39, id=4, shade=0.7)
            size = h * g.uniform(0.125, 0.17)
            self.clump(c, size, np.asarray(color) * g.uniform(0.8, 1.35), leaves, size * 0.30, 0.55, leaves < 40)
            if i >= clumps - vines:
                for _ in range(2):
                    b = g.uniform(0, TAU)
                    self.vine(c + (size * 0.7 * math.cos(b), size * 0.7 * math.sin(b), -size * 0.3), h * g.uniform(0.25, 0.62), GREENS[g.integers(5)])

    def palm(self, at, h, color, count=11):
        g, x, y = self.rng, at[0], at[1]
        a, lean = g.uniform(0, TAU), g.uniform(0.08, 0.28) * h
        t = np.linspace(0, 1, 7)
        M = np.stack([x + lean * t ** 2 * math.cos(a), y + lean * t ** 2 * math.sin(a), h * t], 1)
        q = np.linspace(0, TAU, 8)
        R = h * (0.030 - 0.010 * t) + h * 0.02 * np.exp(-t * 14)
        self.surface(np.stack([M[:, 0, None] + R[:, None] * np.cos(q), M[:, 1, None] + R[:, None] * np.sin(q), np.repeat(M[:, 2, None], 8, 1)], 2), (0.30, 0.22, 0.13), out=(x, y, h / 2), rough=0.9, pattern=39, id=4, shade=np.full(56, 0.8))
        for i in range(count):
            self.frond(M[-1], i * TAU / count * 1.0 + g.uniform(-0.2, 0.2), h * g.uniform(0.42, 0.58) + 6, g.uniform(0.15, 0.75), g.uniform(0.6, 1.0), h * 0.13 + 2, np.asarray(color) * g.uniform(0.8, 1.35), 11)

    def rock(self, at, r, color=(0.27, 0.26, 0.20), squash=0.7, n=10):
        self.ball(at, r, np.asarray(color) * self.rng.uniform(0.8, 1.2), n, squash=squash, bumps=0.30, pattern=39, id=5, rough=0.9)

    def stone(self, at, size, turn, color=STONE, id=2, **k):
        self.box(at, size, np.asarray(color) * self.rng.uniform(0.88, 1.10), turn, pattern=39, id=id, rough=0.9, **k)

    # ---- the ruins
    def head(self, at, turn, h, fine=1.0, tilt=0.0, roll=0.0, sink=0.0, color=PALE):
        """A carved guardian that is no known animal, a bit owl and a bit cat: ringed eyes, a beak in steps, a collar of feathers, a band with studs and a crown"""
        m, n = int(66 * fine), int(80 * fine) | 1
        z, u = np.linspace(0, 1, m)[:, None], np.linspace(-1, 1, n)[None]
        th = math.pi * np.sign(u) * np.abs(u) ** 1.55
        a = 0.36 * (0.80 + 0.20 * step(0.0, 0.22, z)) * (1 + 0.10 * step(0.72, 1.0, z))
        w = 0.37 * (0.72 + 0.28 * step(0.0, 0.34, z)) * (1 + 0.14 * step(0.74, 1.0, z))
        r = (np.abs(np.cos(th) / a) ** 3.2 + np.abs(np.sin(th) / w) ** 3.2) ** (-1 / 3.2)
        x, y = r * np.cos(th), r * np.sin(th)
        f, s = step(0.05, 0.25, np.cos(th)), np.abs(y)
        e, ray = np.hypot((s - 0.172) / 1.05, z - 0.535), np.arctan2(z - 0.535, s - 0.172)
        eye = -0.055 * (1 - step(0.118, 0.136, e)) + 0.080 * (1 - step(0.082, 0.096, e)) - 0.034 * (1 - step(0.046, 0.058, e)) + 0.034 * (1 - step(0.016, 0.030, e))
        eye = eye + 0.020 * (np.cos(ray * 11) > 0) * step(0.140, 0.150, e) * (1 - step(0.196, 0.206, e)) * (s > 0.09)
        tip = z - 0.42 * s
        brow = 0.075 * step(0.625, 0.645, tip) * (1 - step(0.690, 0.710, tip)) * (1 - step(0.32, 0.35, s))
        nw = 0.100 * np.clip((z - 0.255) / 0.25, 0, 1) ** 0.75
        beak = 1 - step(nw - 0.008, nw + 0.012, s)
        nose = beak * step(0.255, 0.275, z) * (1 - step(0.655, 0.675, z)) * (0.070 + 0.075 * np.sin(math.pi * np.clip((z - 0.20) / 0.46, 0, 1)) + 0.022 * (z > 0.40) + 0.022 * (z > 0.52)) * (1 - 0.35 * s / 0.1)
        row = np.floor(z / 0.072)
        col_ = (y / 0.092 + 0.5 * (row % 2)) % 1 - 0.5
        lip = np.hypot(col_ * 0.092, z - (row + 0.95) * 0.072)
        mouth = (0.052 - 0.020 * lip / 0.07) * (lip < 0.064) * (z < 0.216)
        cheek = -0.024 * (np.abs(((s - 0.23) + (z - 0.33) * 0.8) % 0.050 - 0.025) < 0.010) * step(0.225, 0.235, s) * (1 - step(0.36, 0.37, s)) * step(0.23, 0.25, z) * (1 - step(0.37, 0.39, z))
        band = 0.040 * step(0.735, 0.745, z) * (1 - step(0.815, 0.825, z)) + 0.022 * (np.hypot(((th / TAU * 26) % 1 - 0.5) * 0.085, z - 0.78) < 0.024)
        crown = step(0.825, 0.84, z) * (0.030 * np.abs(np.cos(th * 11)) ** 0.7 + 0.050 * (z - 0.82) / 0.18)
        gem = 0.055 * (np.hypot(y, z - 0.80) < 0.062) - 0.03 * (np.hypot(y, z - 0.80) < 0.030)
        d = f * (eye + brow + nose + mouth + cheek + gem) + band + crown
        P = np.stack([x + d * np.cos(th * 0.55), y + d * np.sin(th * 0.55), np.repeat(z, n, 1)], 2)
        top = P[-1:].copy()
        P = np.vstack([P, np.concatenate([top * (0.75, 0.75, 1) + (0, 0, 0.012), top * (0, 0, 1) + (0, 0, 0.02)])])
        c, q, C, S = math.cos(tilt), math.sin(tilt), math.cos(roll), math.sin(roll)
        turned = np.array([[c, 0, q], [0, 1, 0], [-q, 0, c]]) @ np.array([[1, 0, 0], [0, C, -S], [0, S, C]])
        place = lambda V: self.turned(np.asarray(V, float).reshape(-1, 3) @ turned.T * h, (at[0], at[1], at[2] - sink * h), turn)
        deep = np.zeros(P.shape[:2])
        deep[:-2] = np.clip(f * (np.minimum(eye, 0) * 7 + cheek * 10 - 0.5 * (z < 0.216) * (lip >= 0.064)), -0.55, 0.05)
        col = np.asarray(color, float) * np.ones(P.shape)
        paint = lambda mask, k: np.where(np.pad(np.broadcast_to(mask, d.shape), ((0, 2), (0, 0)))[..., None], np.asarray(k) * 0.8 + 0.10, col)
        col = paint((z > 0.745) & (z < 0.815), TEAL)
        col = paint((np.hypot(y, z - 0.80) < 0.062) & (f > 0.5), OCHRE)
        col = paint((nose > 0.05) & (f > 0.5), OCHRE)
        col = paint((brow > 0.04) & (f > 0.5), RED)
        col = paint((mouth > 0) & (row == 1) & (f > 0.5), TEAL)
        V = place(P)
        self.surface(V.reshape(P.shape), col, out=place((0, 0, 0.5))[0], rough=0.85, pattern=39, id=3, shade=np.clip((0.62 + 0.38 * np.clip(V[:, 2] / 30, 0, 1)).reshape(P.shape[:2]) * (1 + deep), 0, 1))
        for sign in (-1, 1):                                        # ears with big round plugs
            for r_, a0, a1, k in ((0.105, 0.33, 0.43, color), (0.075, 0.42, 0.46, TEAL), (0.035, 0.45, 0.49, OCHRE)):
                A, B = place([(0.02, sign * a0, 0.44), (0.02, sign * a1, 0.44)])
                self.bar(A, B, r_ * h, k, 14, pattern=39, id=3, rough=0.85)
                self.fan(B, B - A, r_ * h, k, 14)

    def fan(self, at, n, r, color, k=12, **more):
        """A round lid"""
        n = np.asarray(n, float) / np.linalg.norm(n)
        u = np.cross(n, (0, 0, 1.0) if abs(n[2]) < 0.9 else (1.0, 0, 0))
        u /= np.linalg.norm(u)
        t = np.linspace(0, TAU, k, endpoint=False)
        P = np.vstack([at, at + r * (np.outer(np.cos(t), u) + np.outer(np.sin(t), np.cross(n, u)))])
        self.add(P, np.tile(n, (k + 1, 1)), [(0, 1 + i, 1 + (i + 1) % k) for i in range(k)], color, **dict(dict(pattern=39, id=3, rough=0.85), **more))

    def pyramid(self, at, turn, base, h, tiers, green=0.5, temple=True, broken=0.1):
        """Its stairs look to the direction turn"""
        g, c, s = self.rng, math.cos(turn), math.sin(turn)
        put = lambda u, v, z: (at[0] + c * u - s * v, at[1] + s * u + c * v, z)
        tall, wide = h / tiers, lambda q: base * (1 - 0.70 * q / tiers)
        for i in range(tiers):
            w = wide(i)
            self.stone(put(0, 0, i * tall), (w, w, tall * 0.80), turn, STONE, taper=0.965)
            self.stone(put(0, 0, (i + 0.62) * tall), (w * 0.985, w * 0.985, tall * 0.13), turn, (RED, TEAL)[i % 2])
            self.stone(put(0, 0, (i + 0.80) * tall), (w * 1.005, w * 1.005, tall * 0.20), turn, PALE, bottom=True)
            for side in range(4):                                   # what grows on the steps, blocks that moved
                for _ in range(max(int(w / 34), 2)):
                    a, v = side * math.pi / 2, g.uniform(-0.48, 0.48) * w
                    if side == 0 and abs(v) < base * 0.15:
                        continue
                    edge = wide(i) / 2 - (wide(i) - wide(i + 1)) * 0.25
                    u_, v_ = edge * math.cos(a) - v * math.sin(a), edge * math.sin(a) + v * math.cos(a)
                    q = g.random()
                    if q < green:
                        self.clump(put(u_, v_, (i + 1) * tall + 2), g.uniform(0.18, 0.42) * tall + 3, GREENS[g.integers(5)], 18, squash=0.7, blade=True)
                    elif q < green + 0.18:
                        n = np.array((math.cos(turn + a), math.sin(turn + a), 0))
                        for k in range(3):
                            self.vine(np.array(put(u_, v_, (i + 1) * tall)) + n * (edge * 0 + (wide(i) - wide(i + 1)) * 0.27) + (k * 4 * n[1], -k * 4 * n[0], 0), tall * g.uniform(0.5, 1.5), GREENS[g.integers(5)])
                    elif q < green + 0.18 + broken:
                        self.stone(put(u_, v_, (i + 1) * tall), (g.uniform(8, 15), g.uniform(8, 13), g.uniform(5, 9)), turn + g.uniform(-0.6, 0.6), DARK)
        top, run, sw = tiers * tall, wide(0) / 2 - wide(tiers) / 2 + 4, base * 0.20
        steps = int(top / 6.5)
        for k in range(steps):                                      # the stairs
            u = wide(tiers) / 2 - 3 + run * 1.10 * (1 - (k + 0.5) / steps)
            self.stone(put(u - 5, 0, top * k / steps - 6), (run * 1.10 / steps + 10, sw, top / steps + 6), turn, PALE)
        for sign in (-1, 1):
            a, b = np.array(put(wide(tiers) / 2 + run * 1.16, sign * sw * 0.58, 4)), np.array(put(wide(tiers) / 2 - 1, sign * sw * 0.58, top + 7))
            d, up, n = b - a, np.array((0, 0, 1.0)), np.array((-s, c, 0)) * sw * 0.075
            for P in ([a - n, b - n, b + n, a + n], [a - n - up * 16, b - n - up * 16, b - n, a - n], [a + n - up * 16, b + n - up * 16, b + n, a + n]):
                self.quad(P, np.asarray(STONE), pattern=39, id=2, rough=0.9)
            self.stone(put(wide(tiers) / 2 + run * 1.16 + 5, sign * sw * 0.58, 0), (15, 17, 17), turn, PALE)
            self.head(put(wide(tiers) / 2 + run * 1.16 + 5, sign * sw * 0.58, 17), turn, base * 0.075, 0.30)
        if temple:
            w, z = wide(tiers) * 0.80, top
            t = tall * 1.15
            self.stone(put(-w * 0.05, 0, z), (w * 0.80, w * 0.98, t), turn, PALE, taper=0.96)
            for v in (-0.30, 0, 0.30):                              # three doors
                self.box(put(w * 0.347, v * w, z), (w * 0.02, w * 0.17, t * 0.72), (0.012, 0.012, 0.010), turn, rough=1.0)
                self.stone(put(w * 0.36, v * w, z + t * 0.72), (w * 0.05, w * 0.22, t * 0.08), turn, OCHRE, bottom=True)
            self.stone(put(-w * 0.05, 0, z + t), (w * 0.92, w * 1.10, t * 0.16), turn, RED, bottom=True)
            self.stone(put(-w * 0.05, 0, z + t * 1.16), (w * 0.80, w * 0.98, t * 0.42), turn, STONE, taper=0.80)
            for k in range(7):                                      # the comb on the roof
                hh = t * (0.95 - 0.13 * abs(k - 3))
                self.stone(put(-w * 0.10, (k - 3) * w * 0.108, z + t * 1.56), (w * 0.10, w * 0.085, hh), turn, (TEAL, PALE, RED, OCHRE)[abs(k - 3)])
            for _ in range(4):
                self.clump(put(g.uniform(-0.4, 0.2) * w, g.choice((-1, 1)) * g.uniform(0.3, 0.5) * w, z + t * 1.2), t * 0.28, GREENS[g.integers(5)], 24)

    def pillar(self, at, turn, h, face=True):
        self.stone((*at, 0), (h * 0.36, h * 0.36, h * 0.12), turn, DARK)
        self.stone((*at, h * 0.12), (h * 0.24, h * 0.24, h * 0.42), turn, STONE, taper=0.94, id=3)
        self.stone((*at, h * 0.30), (h * 0.245, h * 0.245, h * 0.06), turn, (RED, TEAL, OCHRE)[self.rng.integers(3)], id=3)
        self.stone((*at, h * 0.54), (h * 0.32, h * 0.32, h * 0.07), turn, PALE, bottom=True)
        if face:
            self.head((*at, h * 0.61), turn, h * 0.42, 0.36)

    # ---- animals
    def parrot(self, at, turn, size, color, fly=0.0):
        """size: from beak to tail. fly: 0 sits, else how high the wings are"""
        put = lambda V: self.turned(np.asarray(V, float).reshape(-1, 3) * size, at, turn)
        a, r = np.linspace(0, TAU, 9), np.array((0.01, 0.075, 0.105, 0.095, 0.05, 0.02))
        up = 0.15 if fly else 0.9
        x = np.array((-0.30, -0.18, -0.02, 0.12, 0.22, 0.27))
        axis = np.stack([x * math.cos(up), 0 * x, x * math.sin(up)], 1)
        body = axis[:, None] + r[:, None, None] * np.stack([-np.sin(up) * np.cos(a), np.sin(a), np.cos(up) * np.cos(a)], 1)[None]
        self.surface(put(body).reshape(6, 9, 3), color[0], out=put((0, 0, 0))[0], rough=0.6, shade=np.full(54, 0.95))
        h = axis[-2] + (0.04, 0, 0.05)
        self.ball(put(h)[0], 0.085 * size, color[0], 10, rough=0.6, shade=0.95)
        self.ball(put(h + (0.055, 0, 0.0))[0], 0.050 * size, (0.75, 0.72, 0.62), 8, rough=0.6, shade=0.95)
        self.leaves(put(h + (0.07, 0, 0.03)), put((0.6, 0, -0.55)) - put((0, 0, 0)), [(0, 0, 1)], 0.13 * size, 0.08 * size, (0.03, 0.03, 0.03), 0.9, 0.3)
        for sign in (-1, 1):
            self.ball(put(h + (0.045, sign * 0.066, 0.03))[0], 0.018 * size, (0.01, 0.01, 0.01), 6, rough=0.2)
            for k in range(6 if fly else 3):                        # wings: three colours, one behind the other
                q = k / 5
                D = (-0.55 + 0.15 * q, sign * (0.25 + q), fly * (0.2 + q)) if fly else (-0.6, sign * 0.10, -0.75)
                W = (0.08 - 0.02 * k, sign * (0.07 + 0.10 * k), 0.06 + fly * 0.10 * k) if fly else (0.02 - 0.05 * k, sign * 0.095, 0.06 - 0.05 * k)
                self.leaves(put(W), put(D) - put((0, 0, 0)), [(0, sign * 0.3, 1.0)] if fly else [(0, sign, 0.4)], (0.34 if fly else 0.30) * size, 0.15 * size, color[min(k // 2 if fly else k, 2)], 0.95, 0.0)
        for k in (-1, 0, 1):
            self.leaves(put(axis[0] + (0.06, 0, 0)), put((-1, k * 0.13, -0.05 if fly else -1.2)) - put((0, 0, 0)), [(0, 0, 1.0)], 0.52 * size, 0.07 * size, color[1 if k else 0], 0.95, 0.0)


FEATHERS = [((0.75, 0.03, 0.02), (0.90, 0.55, 0.03), (0.02, 0.14, 0.60)), ((0.02, 0.24, 0.70), (0.90, 0.58, 0.04), (0.01, 0.10, 0.42)), ((0.05, 0.50, 0.08), (0.80, 0.06, 0.03), (0.02, 0.20, 0.60)), ((0.92, 0.50, 0.02), (0.75, 0.05, 0.02), (0.05, 0.35, 0.10))]

WAY = np.array([(-668, 40, 40, 44), (-600, 36, 40, 48), (-520, 50, 28, 40), (-450, 44, 17, 36), (-385, 58, 7, 34), (-335, 120, 3, 30), (-275, 225, 2.2, 28), (-160, 312, 1.8, 28), (-20, 345, 1.6, 30), (140, 338, 1.5, 30), (290, 268, 1.4, 30), (405, 160, 1.3, 32), (540, 70, 1.2, 36), (720, 10, 1.1, 42), (985, -40, 1.0, 50)], float)


def stream():
    """The middle of the water, finely: x, y, z and half its width; the water comes down over steps"""
    t = np.linspace(0, len(WAY) - 1, 140)
    k = np.clip(t.astype(int), 0, len(WAY) - 2)
    q = lambda i: WAY[np.clip(i, 0, len(WAY) - 1)]
    f = (t - k)[:, None]
    a, b, c, d = q(k - 1), q(k), q(k + 1), q(k + 2)
    S = 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f ** 2 + (3 * b - a - 3 * c + d) * f ** 3)
    return np.column_stack([S[:, :2], (b + (c - b) * step(0.62, 0.90, f))[:, 2], S[:, 3] * 0.80])


def water(b, S, rocks=True):
    t = np.gradient(S[:, :2], axis=0)
    t /= np.hypot(*t.T)[:, None]
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(S[:, :2], axis=0).T))])
    u = np.linspace(-1, 1, 9)
    P = np.stack([S[:, 0, None] + n[:, 0, None] * S[:, 3, None] * u, S[:, 1, None] + n[:, 1, None] * S[:, 3, None] * u, np.repeat(S[:, 2, None], 9, 1)], 2)
    lean = np.where(S[:, 2] < 6, 3.2, 0.0) * np.sum(n * S[:, :2], 1) / np.hypot(*S[:, :2].T)          # it leans a little to the middle, else nobody sees it from so low
    P[..., 2] += lean[:, None] * u + np.abs(lean)[:, None]
    b.surface(P, (0.03, 0.15, 0.13), along=np.repeat(s[:, None], 9, 1), across=np.repeat(((u + 1) * 50)[None], len(S), 0), rough=0.10, pattern=38, shade=np.full(P.shape[:2], 0.9))
    for sign in (-1, 1):                                            # banks of earth and moss
        off, up = np.array((0.94, 1.10, 1.45, 2.1, 3.0)), np.array((-1.5, 1.2, 2.0, 0.55, 0.0))
        z = np.where(off > 1.8, S[:, 2, None] * np.where(off > 2.5, 0, 0.62) - (off > 2.5) * 0.4, S[:, 2, None] + up * np.clip(S[:, 2, None] / 4, 0.5, 1.6))
        z[:, :3] += (lean * sign + np.abs(lean))[:, None]
        w = sign * (S[:, 3, None] * np.minimum(off, 1.45) + np.maximum(off - 1.45, 0) * (10 + 1.1 * S[:, 2, None]))
        Q = np.stack([S[:, 0, None] + n[:, 0, None] * w, S[:, 1, None] + n[:, 1, None] * w, z], 2)
        b.surface(Q, (0.16, 0.17, 0.07), rough=0.95, pattern=39, id=5, shade=np.full(z.shape, 0.85))
    if rocks:
        g = b.rng
        for i in range(2, len(S) - 2, 1):
            for sign in (-1, 1):
                if g.random() < (0.9 if S[i, 2] > 3 else 0.5):
                    p = S[i, :2] + n[i] * sign * S[i, 3] * g.uniform(0.95, 1.30)
                    r = g.uniform(2.2, 5.5) * (1.5 if S[i, 2] > 5 else 1)
                    b.rock((*p, S[i, 2] + r * 0.15 + max(sign * lean[i], 0) * 2), r, n=6)
            if S[i, 2] > 5 and g.random() < 0.25:
                b.rock((*(S[i, :2] + n[i] * g.uniform(-0.7, 0.7) * S[i, 3]), S[i, 2]), g.uniform(3, 6), n=6)
    return n


def cliff(b):
    """A wall of rock with a jungle on top; the water falls over it"""
    g = b.rng
    y, q = np.linspace(-215, 330, 100), np.linspace(0, 1, 34)
    Y, T = np.meshgrid(y, q)
    ends = step(-215, -120, Y) * (1 - step(210, 330, Y))
    H = (175 + 34 * np.sin(Y * 0.021 + 1) + 16 * np.sin(Y * 0.057)) * (0.30 + 0.70 * ends)
    gap = np.exp(-((Y - 40) / 46.0) ** 4)
    H = H * (1 - gap) + 196 * gap
    Z = H * np.minimum(T / 0.80, 1)
    back = np.maximum(T - 0.80, 0) / 0.20 * 190
    ledge = 11 * np.floor(Z / 31 + 0.35 * np.sin(Y * 0.045)) - 9 * step(0.6, 0.95, (Z / 31 + 0.35 * np.sin(Y * 0.045)) % 1)
    rough = 13 * np.sin(Y * 0.083 + 2 * np.sin(Z * 0.02)) + 8 * np.sin(Y * 0.19 + Z * 0.05) + 5 * np.sin(Z * 0.11 + Y * 0.31)
    X = -690 - ledge * 0.8 + rough * (1 - 0.65 * gap) * (T < 0.81) - back - 55 * (1 - ends) - 26 * gap
    b.surface(np.stack([X, Y, np.where(T > 0.8, H + 5 * np.sin(Y * 0.1 + X * 0.07), Z)], 2), (0.33, 0.29, 0.21), out=(-960, 40, 60), rough=0.95, pattern=39, id=5, shade=np.clip(0.55 + 0.45 * Z / H, 0, 1))
    u, t = np.linspace(-1, 1, 13), np.linspace(0, 1, 24)           # the fall: out over the edge, then down
    U, V = np.meshgrid(u, t)
    x = -735 + 58 * np.minimum(V / 0.16, 1) ** 0.8 + 12 * np.maximum(V - 0.16, 0) + 3.5 * np.cos(U * 7)
    z = np.where(V < 0.16, 202 - 7 * (V / 0.16) ** 2, 195 - 156 * ((V - 0.16) / 0.84))
    P = np.stack([x, 40 + U * (29 + 10 * V + 3 * np.sin(V * 11 + U)), z], 2)
    b.surface(P, (0.30, 0.42, 0.42), out=(-900, 40, 60), along=V * 230, across=110 + (U + 1) * 50, rough=0.35, pattern=38, shade=np.full(V.shape, 1.0))
    for sign in (-1, 1):                                            # two thinner ones beside it
        w, y0, h = 7 if sign > 0 else 5, 40 + sign * 66, 150 if sign > 0 else 118
        U, V = np.meshgrid(np.linspace(-1, 1, 5), np.linspace(0, 1, 12))
        P = np.stack([-664 + 6 * V + 4 * np.sin(V * 9), y0 + U * w * (0.7 + 0.6 * V), 36 + h * (1 - V)], 2)
        b.surface(P, (0.30, 0.42, 0.42), out=(-900, y0, 60), along=V * h, across=110 + (U + 1) * 50, rough=0.35, pattern=38, shade=np.full(V.shape, 1.0))
    for _ in range(46):                                             # green on the ledges and along the top
        v = g.uniform(-200, 320)
        if abs(v - 40) < 52:
            continue
        j = np.argmin(np.abs(y - v))
        i = g.integers(6, 28)
        b.clump((X[i, j] + 4, v, min(Z[i, j], H[i, j]) + 3), g.uniform(9, 20), GREENS[g.integers(5)], 24, squash=0.7, blade=True)
        if g.random() < 0.6:
            b.vine((X[26, j] + 14, v + 5, H[26, j] + 2), g.uniform(40, 120), GREENS[g.integers(5)], 0.5)
    for v in (-150, -75, -25, 112, 165, 230):
        j = np.argmin(np.abs(y - v))
        z0 = H[27, j]
        for _ in range(3):
            b.clump((-742 + g.uniform(-25, 15), v + g.uniform(-22, 22), z0 + g.uniform(16, 46)), g.uniform(24, 40), GREENS[g.integers(5)], 44, 11, 0.8)
    for v, k in ((-0.98, 12), (-0.30, 6), (0.36, 7), (1.02, 13)):      # rocks at its edge
        b.rock((-712, 40 + 32 * v, 197), k, n=8)
    b.rock((-683, 26, 118), 10, n=8)
    b.rock((-682, 58, 84), 11, n=8)
    for _ in range(26):                                             # rocks at its foot, around the pool
        a = g.uniform(-1.9, 1.9)
        b.rock((-655 + 34 * math.cos(a * 1.4), 40 + 64 * math.sin(a), 38), g.uniform(7, 15), n=8)


def bridge(b, A, B, sag, wide=15.0):
    """A bridge of ropes and planks between two places"""
    g, A, B = b.rng, np.asarray(A, float), np.asarray(B, float)
    d = (B - A) / np.linalg.norm(B - A)
    n = np.array((-d[1], d[0], 0))
    n /= np.linalg.norm(n)
    way = lambda t: A + (B - A) * t - (0, 0, 4 * sag * t * (1 - t))
    count = int(np.linalg.norm(B - A) / 4.6)
    for i in range(count):
        t = (i + 0.5) / count
        if g.random() < 0.07:
            continue
        p, k = way(t), way(t + 0.02) - way(t - 0.02)
        k /= np.linalg.norm(k)
        k, m = k * 1.75, n * wide / 2 * g.uniform(0.92, 1.08)
        c, up = np.asarray(WOOD) * g.uniform(0.9, 2.0), np.array((0, 0, 0.9))
        for P in ([p - k - m, p + k - m, p + k + m, p - k + m], [p - k - m - up, p - k - m, p - k + m, p - k + m - up], [p + k - m - up, p + k - m, p + k + m, p + k + m - up], [p - k - m - up, p + k - m - up, p + k - m, p - k - m], [p - k + m - up, p + k + m - up, p + k + m, p - k + m]):
            b.quad(P, c, pattern=3, rough=0.9, shade=0.95)
    t = np.linspace(0, 1, 15)
    for sign in (-1, 1):
        low, high = [np.array([way(q) + n * sign * wide / 2 + (0, 0, z) for q in t]) for z in (-0.6, 11.5)]
        for i in range(14):
            b.bar(low[i], low[i + 1], 0.55, ROPE, 5, pattern=3, shade=0.9)
            b.bar(high[i], high[i + 1], 0.62, ROPE, 5, pattern=3, shade=0.95)
            b.bar(low[i], high[i], 0.28, ROPE, 4, pattern=3, shade=0.9)
            b.bar(low[i], (high[i] + high[i + 1]) / 2, 0.20, ROPE, 3, pattern=3, shade=0.9)
        for end, out in ((A, -d), (B, d)):
            p = end + n * sign * (wide / 2 + 1.5) + out * 3
            b.bar(p - (0, 0, 32), p + (0, 0, 19), 2.3, WOOD, 9, pattern=39, id=4)
            b.lathe(p + (0, 0, 19), [(2.3, 0), (3.3, 1), (3.0, 4), (1.4, 6.5), (0, 7)], OCHRE, 9, pattern=39, id=3, rough=0.8)
            b.lathe(p + (0, 0, 10), [(2.9, 0), (3.0, 3)], ROPE, 8, pattern=3)


def build(night=False):
    sky, ground = (0.36, 0.46, 0.50), (0.13, 0.16, 0.07)
    more = tuple(1.35 * q for q in sky)                             # the shade side of the ruins gets more light than the things on the board
    b, far = Jungle(1000, more, ground, 21), Jungle(4000, sky, ground, 22)
    g = b.rng
    S = stream()
    water(b, S)
    cliff(b)
    full = []                                                       # (x, y, radius) of what already stands somewhere

    def free(p, r, near=250):
        return np.hypot(*p) - r > near and np.all(np.hypot(*(S[:, :2] - p).T) > S[:, 3] + r + 4) and all(np.hypot(p[0] - x, p[1] - y) > r + q for x, y, q in full) and not (p[0] < -560 and -230 < p[1] < 340)

    # big things
    facing = lambda p: math.atan2(-p[1], -p[0])
    for a, d, base, h, tiers, green, temple, turn in ((253, 700, 400, 178, 7, 0.40, True, 0.0), (331, 650, 290, 138, 5, 0.62, True, 0.32), (62, 690, 300, 132, 5, 0.55, True, -0.2)):
        p = polar(a, d)
        b.pyramid(p, facing(p) + turn, base, h, tiers, green, temple)
        full.append((*p, base * 0.66))
    bridge(b, (-432, -42, 45), (-436, 140, 45), 13)
    for v, sign in ((-42, -1), (140, 1)):                           # stone landings
        b.stone((-433, v + sign * 14, 0), (42, 34, 44), 0, STONE, taper=0.86)
        b.stone((-433, v + sign * 34, 0), (36, 26, 28), 0, DARK, taper=0.88)
        full.append((-433, v + sign * 24, 34))
    for a, d, h, tilt, roll, sink, turn in ((214, 372, 112, 0.0, 0.03, 0.06, 0.12), (296, 345, 74, -0.16, 0.20, 0.10, -0.10), (97, 470, 118, 0.05, -0.05, 0.05, 0.0), (18, 520, 104, -0.08, -0.10, 0.08, 0.15)):
        p = polar(a, d)
        b.head((*p, 0), facing(p) + turn, h, 1.0 if d < 400 else 0.75, tilt, roll, sink)
        full.append((*p, h * 0.5))
        for k in range(9):                                          # it lies in green
            e = facing(p) + math.pi + g.uniform(-2.0, 2.0)
            b.clump((p[0] + h * 0.50 * math.cos(e), p[1] + h * 0.50 * math.sin(e), h * 0.05), h * g.uniform(0.10, 0.19), GREENS[g.integers(5)], 34)
        top = np.array((p[0], p[1], h * (1 - sink)))
        for k in range(3):
            e = g.uniform(0, TAU)
            b.clump(top + (h * 0.2 * math.cos(e), h * 0.2 * math.sin(e), 1), h * g.uniform(0.08, 0.13), GREENS[g.integers(5)], 30, squash=0.5)
        for k in range(5):
            e = facing(p) + g.choice((-1, 1)) * g.uniform(0.75, 1.9)
            b.vine(top + (h * 0.47 * math.cos(e), h * 0.47 * math.sin(e), 0), h * g.uniform(0.4, 0.8), GREENS[g.integers(5)])
    # a gate, half fallen
    p = polar(352, 372)
    turn, s = facing(p), np.array((-math.sin(facing(p)), math.cos(facing(p))))
    for sign, h in ((-1, 74), (1, 74)):
        q = p + s * sign * 32
        for k in range(5):
            b.stone((*(q + g.uniform(-0.8, 0.8, 2)), k * h / 5), (22 - k * 0.6, 22 - k * 0.6, h / 5), turn + g.uniform(-0.05, 0.05), (STONE, PALE)[k % 2])
        b.head((*(q + 9 * np.array((math.cos(turn), math.sin(turn)))), 14), turn, 26, 0.32)
    b.stone((*p, 74), (26, 104, 13), turn, PALE, bottom=True)
    b.stone((*p, 78), (27, 100, 5), turn, RED, bottom=True)
    b.stone((*(p - s * 9), 87), (22, 74, 11), turn + 0.02, STONE, bottom=True)
    b.lathe((*p, 98), [(9, 0), (14, 4), (14, 7), (0, 9)], OCHRE, 16, pattern=39, id=3, rough=0.85)
    for k in range(7):
        b.vine((*(p + s * (k - 3) * 11 + 13.6 * np.array((math.cos(turn), math.sin(turn)))), 86), g.uniform(14, 44), GREENS[g.integers(5)])
    for k in range(4):
        b.clump((*(p + s * g.uniform(-44, 44)), 90 + g.uniform(-2, 8)), g.uniform(7, 12), GREENS[g.integers(5)], 34)
    full.append((*p, 56))
    # giant trees
    for a, d, h, r in ((190, 430, 250, 13), (232, 452, 300, 16), (278, 450, 270, 15), (313, 470, 320, 17), (6, 590, 240, 14), (38, 660, 250, 16), (80, 690, 280, 18), (112, 540, 270, 16), (143, 440, 240, 13), (285, 800, 330, 18), (222, 800, 330, 18), (350, 800, 320, 17), (24, 850, 320, 18), (92, 900, 330, 18), (120, 760, 330, 18)):
        p = polar(a, d)
        near = d < 600
        b.giant(p, h, r, {143: (0.62, 0.20, 0.015), 350: (0.55, 0.07, 0.03), 222: (0.60, 0.34, 0.02)}.get(a, GREENS[g.integers(5)]),        # three of them stand in bloom
                13 if near else 7, 42 if near else 24, 6 if near else 2, 7 if near else 5)
        full.append((*p, r * 2.4))
    # columns of the old square
    for a, h in ((202, 40), (229, 44), (243, 38), (264, 44), (281, 38), (314, 42), (331, 46), (12, 42), (33, 46), (140, 40)):
        p = polar(a, 278)
        if a == 243:
            b.stone((*p, 0), (15, 15, 5), facing(p), DARK)
            b.bar((*(p + (-4, 14)), 5.2), (*(p + (16, 34)), 5.2), 5.2, STONE, 12, pattern=39, id=3, rough=0.9)
        else:
            b.pillar(p, facing(p), h, a != 281)
        full.append((*p, 13))
    # what grows below
    tries = lambda count, lo, hi: (polar(g.uniform(0, 360), lo + (hi - lo) * g.random() ** 0.75) for _ in range(count))
    for p in tries(95, 330, 900):
        h, way_ = g.uniform(55, 120) * (1 + np.hypot(*p) / 1500), math.degrees(math.atan2(p[1], p[0])) % 360
        if any(abs(way_ - q) < 9 for q in (214, 253, 331, 62, 296)) and np.hypot(*p) < 640 or 172 < way_ < 184:      # nothing in front of the ruins and the water
            continue
        if free(p, 12):
            b.palm(p, h, GREENS[g.integers(5)], 8)
            full.append((*p, 16))
    for p in tries(135, 300, 960):
        r = g.uniform(12, 25) * (0.7 + np.hypot(*p) / 900)
        if free(p, r * 0.7):
            b.clump((*p, r * 0.45), r, ((0.62, 0.07, 0.03), (0.65, 0.33, 0.02), (0.60, 0.17, 0.02))[g.integers(3)] if g.random() < 0.13 else GREENS[g.integers(5)], (36 if np.hypot(*p) < 600 else 18), r * 0.42, blade=np.hypot(*p) > 480)
            full.append((*p, r * 0.55))
    for p in tries(130, 246, 520):
        if free(p, 5, 240):
            b.broad((*p, 0), g.uniform(11, 26), GREENS[g.integers(5)], 7)
            full.append((*p, 5))
    for p in tries(105, 244, 480):
        if free(p, 5, 238):
            b.fern((*p, 0), g.uniform(9, 19), GREENS[g.integers(5)])
            full.append((*p, 5))
    P = np.array([p for p in tries(1050, 236, 520) if free(p, 1.0, 234)])          # grass
    for k in range(4):
        e = g.uniform(0, TAU, len(P))
        D = np.stack([0.45 * np.cos(e), 0.45 * np.sin(e), np.ones(len(P))], 1)
        b.leaves(np.column_stack([P + g.normal(size=P.shape) * 1.2, np.zeros(len(P))]), D, np.stack([-np.cos(e), -np.sin(e), 1.2 + 0 * e], 1), g.uniform(3.5, 10, len(P)), 0.75, np.array((0.13, 0.30, 0.03)) * g.uniform(0.6, 1.5, (len(P), 1)), 0.85, 0.15, True)
    for p in tries(170, 240, 470):                                  # flowers
        if free(p, 2, 236):
            h, c, a = g.uniform(5, 13), ((0.85, 0.05, 0.03), (0.95, 0.42, 0.02), (0.95, 0.75, 0.08), (0.85, 0.85, 0.80))[g.integers(4)], np.arange(6) * TAU / 6
            b.bar((*p, 0), (*p, h), 0.22, GREENS[0], 3)
            D = np.stack([np.cos(a), np.sin(a), np.full(6, 0.45)], 1)
            b.leaves(np.tile((*p, h), (6, 1)), D, D * 0.4 + (0, 0, 1), h * 0.16 + 1.3, h * 0.10 + 0.9, c, 1.0, 0.1)
            b.ball((*p, h + 0.4), 0.7, (0.9, 0.6, 0.05), 6)
    for p in tries(60, 238, 420):                                   # blocks that fell long ago
        if free(p, 4, 236):
            z = g.uniform(3, 9)
            b.stone((*p, -0.5), (g.uniform(6, 15), g.uniform(6, 12), z), g.uniform(0, 3), (STONE, DARK, PALE)[g.integers(3)], taper=0.94)
            if g.random() < 0.5:
                b.clump((*p, z), z * 0.6, GREENS[g.integers(5)], 14, squash=0.4)
    # birds
    for a, d, z, turn, size, k in ((205, 330, 78, 1.0, 17, 0), (211, 345, 92, 1.2, 15, 1), (150, 380, 74, -1.2, 17, 0), (165, 420, 88, -1.0, 17, 3), (258, 420, 82, 2.4, 18, 1), (264, 445, 96, 2.5, 18, 0), (270, 430, 72, 2.2, 16, 2), (325, 400, 88, -2.0, 18, 0), (333, 420, 74, -2.2, 17, 1), (40, 360, 66, 2.8, 17, 3), (48, 380, 82, 2.9, 17, 0), (95, 380, 90, 3.4, 18, 1), (103, 400, 76, 3.3, 17, 0)):
        b.parrot((*polar(a, d), z), turn, size, FEATHERS[k], g.uniform(0.15, 0.85))
    for a, h, k in ((202, 40, 0), (229, 44, 1), (264, 44, 3), (314, 42, 2), (33, 46, 0), (12, 42, 1)):
        p = polar(a, 278)
        b.parrot((*p, h * 1.01 + 3), facing(p) + g.uniform(-0.9, 0.9), 12, FEATHERS[k])
    # far away: the forest rolls on, then mountains
    n = 180
    a = np.linspace(0, TAU, n + 1)
    lump = lambda q, *w: sum(k * np.sin(q * f + s) for f, k, s in w)
    ridge = lambda q, seed: sum(k * (1 - np.abs(np.sin(q * f + seed * f))) for f, k in ((2.5, 1.0), (5.5, 0.55), (11.5, 0.30), (23.5, 0.16), (41.5, 0.08)))
    D = np.array((985, 1080, 1220, 1420, 1650, 1900.0))
    Z = np.array((0, 0.55, 0.85, 1.0, 1.1, 0.7))[:, None] * (110 + lump(a, (3, 30, 1), (7, 22, 2), (13, 12, 0)))[None]
    far.surface(np.stack([D[:, None] * np.cos(a), D[:, None] * np.sin(a), Z], 2), (0.055, 0.15, 0.03), rough=0.95, pattern=39, id=6, shade=np.full(Z.shape, 0.9))
    q = far.rng
    height = lambda e, d: np.interp(d, D, np.array((0, 0.55, 0.85, 1.0, 1.1, 0.7))) * np.interp(e, a, 110 + lump(a, (3, 30, 1), (7, 22, 2), (13, 12, 0)))
    for _ in range(275):
        e, k = q.uniform(0, TAU), q.random() ** 1.3
        d = 1010 + 640 * k
        r = q.uniform(28, 62) * (1 + 0.4 * k)
        far.ball((d * math.cos(e), d * math.sin(e), height(e, d) + r * 0.35), r, np.array(GREENS[q.integers(5)]) * q.uniform(0.6, 1.6), 8, squash=q.uniform(0.6, 0.95), bumps=0.30, pattern=39, id=6, rough=0.9, shade=0.9)
    for _ in range(28):                                             # single trees that stand out above the others
        e, d = q.uniform(0, TAU), q.uniform(1040, 1500)
        x, y, z, h = d * math.cos(e), d * math.sin(e), height(e, d), q.uniform(110, 190)
        far.bar((x, y, z), (x, y, z + h), h * 0.028, (0.34, 0.28, 0.20), 5, pattern=39, id=4)
        for k in range(4):
            far.ball((x + q.uniform(-0.3, 0.3) * h, y + q.uniform(-0.3, 0.3) * h, z + h * q.uniform(0.9, 1.1)), h * q.uniform(0.18, 0.28), np.array(GREENS[q.integers(5)]) * q.uniform(0.7, 1.2), 8, squash=0.5, bumps=0.3, pattern=39, id=6, rough=0.9, shade=0.9)
    for d0, high, seed, color in ((2250, 400, 0.4, (0.075, 0.135, 0.06)), (3050, 860, 2.1, (0.13, 0.17, 0.14))):
        t = np.linspace(0, 1, 11)
        R = ridge(a, seed)
        R = (R - R.min()) / (R.max() - R.min())
        A, T = np.meshgrid(np.linspace(0, TAU, 171), t)
        R = np.interp(A, a, R)
        crag = 0.13 * np.sin(A * 47 + 6 * T) * (1 - T) + 0.09 * np.sin(A * 83 - 9 * T) * (1 - T)
        z = high * (0.22 + 0.78 * R) * T ** 1.15 * (1 + 0.5 * crag)
        d = d0 + (T - 0.5) * 420 + 260 * crag
        c = np.asarray(color) * np.ones((*A.shape, 3)) + (0.16, 0.13, 0.09) * (step(430, 720, z) * step(-0.1, 0.12, crag))[..., None]
        far.surface(np.stack([d * np.cos(A), d * np.sin(A), z], 2), c, rough=0.95, pattern=39, id=6 if d0 < 2500 else 5, shade=np.full(A.shape, 0.95))
    far.sky_ball()
    return dict(near=b.mesh(), far=far.mesh(), light=np.array(sky), pools=[])