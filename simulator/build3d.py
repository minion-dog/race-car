"""Builds shapes for the places outside (place_*.py): boxes, cylinders, balls, cones, cars, trees. Everything in cm, z = up.

A colour is light (red, green, blue; 0 to 1). rough: 0 = mirror, 1 = chalk. metal: 0 or 1. coat: 0 to 1, a layer of varnish.
pattern: what the light program paints on it (see SOLID in light_programs.py): 0 plain, 3 fine noise, 4 plaster, 20 front of a house with windows,
21 leaves, 22 rock, 23 people on a stand, 24 snow, 254 the sky, 255 shines by itself (the colour may be larger than 1). id: 0 to 255, a number for the pattern"""
import math

import numpy as np

VERTEX = np.dtype([("pos", "<i2", 4), ("normal", "i1", 4), ("color", "u1", 4), ("stuff", "u1", 4), ("light", "<f2", 4)])


class Builder:
    def __init__(self, extent, sky=(0.42, 0.50, 0.62), ground=(0.16, 0.15, 0.14), seed=1):
        """extent = the furthest coordinate (cm): the finer the smaller. sky, ground = the light that comes from above and from below into the shade"""
        self.extent, self.sky, self.ground, self.rng = float(extent), np.array(sky, float), np.array(ground, float), np.random.default_rng(seed)
        self.v, self.i, self.n = [], [], 0

    def add(self, P, N, I, color, rough=0.7, metal=0.0, pattern=0, id=0, coat=0.0, shade=None):
        """Corners P (n, 3), directions N (n, 3), triangles I (m, 3). color: one for all or one for every corner. shade: how open to the sky (0 to 1), by itself a little darker near the ground"""
        P, N, I = np.asarray(P, float), np.asarray(N, float), np.asarray(I, np.int64).reshape(-1, 3)
        N = N / (np.linalg.norm(N, axis=1)[:, None] + 1e-9)
        c = np.broadcast_to(np.asarray(color, float), P.shape)
        up = (0.5 + 0.5 * N[:, 2])[:, None]
        shade = 0.55 + 0.45 * np.clip(P[:, 2] / 12.0, 0, 1) if shade is None else np.broadcast_to(shade, len(P))
        a = np.zeros(len(P), VERTEX)
        a["pos"][:, :3] = np.round(np.clip(P / self.extent, -1, 1) * 32767)
        a["normal"][:, :3] = np.round(N * 127)
        a["color"][:, :3], a["color"][:, 3] = np.round(np.sqrt(np.clip(c, 0, 1)) * 255), round(coat * 255)
        a["stuff"][:] = round(rough * 255), round(metal * 255), int(pattern), int(id) % 256
        a["light"][:, :3] = c if pattern == 255 else (self.sky * up + self.ground * (1 - up)) * np.asarray(shade)[:, None]
        self.v.append(a)
        self.i.append(I + self.n)
        self.n += len(P)

    def mesh(self):
        """(corners, order, extent) for world3d.Mesh"""
        return np.concatenate(self.v), np.concatenate(self.i).astype(np.uint32).reshape(-1), self.extent

    # ---- shapes
    @staticmethod
    def turned(P, at, turn):
        c, s = math.cos(turn), math.sin(turn)
        return np.stack([at[0] + c * P[:, 0] - s * P[:, 1], at[1] + s * P[:, 0] + c * P[:, 1], at[2] + P[:, 2]], 1)

    def box(self, at, size, color, turn=0.0, top=None, bottom=False, taper=1.0, **k):
        """at = middle of the bottom. top = another colour for the roof. taper = how wide the top is against the bottom"""
        x, y, z = size[0] / 2, size[1] / 2, size[2]
        lo = np.array([(-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0)], float)
        hi = lo * (taper, taper, 1) + (0, 0, z)
        for a in range(4):
            b = (a + 1) % 4
            P = np.array([lo[a], lo[b], hi[b], hi[a]])
            self.quad(self.turned(P, at, turn), color, **k)
        k2 = dict(k, pattern=0) if k.get("pattern") == 20 else k
        self.quad(self.turned(hi, at, turn), color if top is None else top, **k2)
        if bottom:
            self.quad(self.turned(lo[::-1], at, turn), color, **k2)

    def quad(self, P, color, **k):
        P = np.asarray(P, float)
        n = np.cross(P[1] - P[0], P[3] - P[0])
        self.add(P, np.tile(n, (4, 1)), [(0, 1, 2), (0, 2, 3)], color, **k)

    def lathe(self, at, outline, color, n=16, smooth=True, turn=0.0, squash=1.0, **k):
        """Something round around a vertical axis: outline = [(radius, height), ...] from the bottom to the top"""
        q = np.asarray(outline, float)
        a = np.linspace(0, 2 * math.pi, n + 1)
        c, s = np.cos(a), np.sin(a) * squash
        for j in range(len(q) - 1) if not smooth else (None,):
            r, z = q[:, 0] if j is None else q[j:j + 2, 0], q[:, 1] if j is None else q[j:j + 2, 1]
            dr, dz = np.gradient(r), np.gradient(z)
            P = np.stack([np.outer(r, c), np.outer(r, s), np.repeat(z[:, None], n + 1, 1)], 2)
            N = np.stack([np.outer(dz, c), np.outer(dz, s), np.repeat(-dr[:, None], n + 1, 1)], 2)
            g = np.arange((len(r) - 1) * (n + 1)).reshape(len(r) - 1, n + 1)[:, :-1].ravel()
            I = np.concatenate([np.stack([g, g + 1, g + n + 2], 1), np.stack([g, g + n + 2, g + n + 1], 1)])
            N2 = self.turned(N.reshape(-1, 3), (0, 0, 0), turn)
            self.add(self.turned(P.reshape(-1, 3), at, turn), N2, I, color, **k)

    def cylinder(self, at, r, h, color, n=16, r2=None, **k):
        r2 = r if r2 is None else r2
        self.lathe(at, [(r, 0), (r2, h)], color, n, **k)
        self.lathe((at[0], at[1], at[2] + h), [(r2, 0), (0, 0.001)], color, n, **k)

    def cone(self, at, r, h, color, n=16, **k):
        self.lathe(at, [(r, 0), (0.0, h)], color, n, **k)

    def ball(self, at, r, color, n=20, squash=1.0, bumps=0.0, **k):
        """at = its middle. squash = height against width. bumps = uneven by this share (rocks, tops of trees)"""
        lat, lon = np.linspace(-math.pi / 2, math.pi / 2, n // 2 + 1), np.linspace(0, 2 * math.pi, n + 1)
        N = np.stack([np.outer(np.cos(lat), np.cos(lon)), np.outer(np.cos(lat), np.sin(lon)), np.repeat(np.sin(lat)[:, None], n + 1, 1)], 2).reshape(-1, 3)
        R = np.ones(len(N))
        if bumps:
            for _ in range(7):
                d = self.rng.normal(size=3)
                R += bumps * 0.45 * np.sin(N @ d * self.rng.uniform(1.5, 3.5) + self.rng.uniform(0, 6))
        g = np.arange((n // 2) * (n + 1)).reshape(n // 2, n + 1)[:, :-1].ravel()
        self.add(np.asarray(at, float) + N * (R * r)[:, None] * (1, 1, squash), N * (1, 1, 1 / squash), np.concatenate([np.stack([g, g + 1, g + n + 2], 1), np.stack([g, g + n + 2, g + n + 1], 1)]), color, **k)

    def bar(self, a, b, r, color, n=8, **k):
        """A round bar from a to b"""
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = (b - a) / (np.linalg.norm(b - a) + 1e-9)
        u = np.cross(d, (0, 0, 1.0) if abs(d[2]) < 0.9 else (1.0, 0, 0))
        u /= np.linalg.norm(u)
        w, t = np.cross(d, u), np.linspace(0, 2 * math.pi, n + 1)
        N = np.outer(np.cos(t), u) + np.outer(np.sin(t), w)
        g = np.arange(n)
        self.add(np.vstack([a + r * N, b + r * N]), np.vstack([N, N]), np.concatenate([np.stack([g, g + 1, g + n + 2], 1), np.stack([g, g + n + 2, g + n + 1], 1)]), color, **k)

    def ribbon(self, way, wide, color, z=0.05, **k):
        """A flat band along a way [(x, y), ...]; color may be a function of the piece number (red and white kerbs)"""
        w = np.asarray(way, float)
        t = np.gradient(w, axis=0)
        t /= np.hypot(*t.T)[:, None] + 1e-9
        n = np.stack([-t[:, 1], t[:, 0]], 1) * wide / 2
        for i in range(len(w) - 1):
            P = [(*(w[i] - n[i]), z), (*(w[i + 1] - n[i + 1]), z), (*(w[i + 1] + n[i + 1]), z), (*(w[i] + n[i]), z)]
            self.quad(P, color(i) if callable(color) else color, **k)

    def ground_map(self, height, color, lo, hi, step, **k):
        """Hills: height(x, y) -> z and color(x, y, z) -> (n, 3), over a square from lo to hi"""
        a = np.arange(lo, hi + step / 2, step)
        x, y = np.meshgrid(a, a)
        z = height(x, y)
        gy, gx = np.gradient(z, step)
        n = len(a)
        g = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
        P = np.stack([x, y, z], 2).reshape(-1, 3)
        self.add(P, np.stack([-gx, -gy, np.ones_like(z)], 2).reshape(-1, 3), np.concatenate([np.stack([g, g + 1, g + n + 1], 1), np.stack([g, g + n + 1, g + n], 1)]), color(*P.T), shade=1.0, **k)

    # ---- whole things
    def toy_car(self, at, turn, color, lamps=0.0):
        """A parked car, 7.5 cm long like the real little ones; lamps > 0: they shine"""
        side = [(-3.7, 0.55), (3.7, 0.55), (3.75, 1.35), (3.5, 1.75), (1.7, 1.95), (0.7, 2.85), (-1.9, 2.95), (-3.2, 2.0), (-3.75, 1.85)]
        q = np.array(side, float)
        wide = np.where(q[:, 1] > 2.2, 1.18, 1.55)
        for a in range(len(q)):
            b = (a + 1) % len(q)
            P = np.array([(q[a, 0], -wide[a], q[a, 1]), (q[a, 0], wide[a], q[a, 1]), (q[b, 0], wide[b], q[b, 1]), (q[b, 0], -wide[b], q[b, 1])])[::-1]
            glass = a in (4, 6)
            self.quad(self.turned(P[::-1], at, turn), (0.02, 0.025, 0.03) if glass else color, rough=0.1 if glass else 0.3, coat=1.0 if glass else 0.8)
        for y in (-1, 1):
            P = np.array([(x, y * w, z) for (x, z), w in zip(q, wide)])
            I = [(0, i, i + 1) for i in range(1, len(q) - 1)]
            self.add(self.turned(P, at, turn), self.turned(np.tile((0, y, 0.2), (len(q), 1)).astype(float), (0, 0, 0), turn), I, color, rough=0.3, coat=0.8)
            W = np.array([(1.35, 1.44, 2.0), (0.55, 1.24, 2.72), (-1.75, 1.24, 2.8), (-2.55, 1.44, 2.1)]) * (1, y, 1) + (0, y * 0.04, 0)
            self.quad(self.turned(W[::-y] if y > 0 else W, at, turn), (0.02, 0.025, 0.03), rough=0.1, coat=1.0)
            for x in (-2.3, 2.35):
                c = self.turned(np.array([(x, y * 1.0, 0.72), (x, y * 1.62, 0.72)]), at, turn)
                self.bar(c[0], c[1], 0.72, (0.02, 0.02, 0.02), 12, rough=0.8)
                self.bar(c[1], c[1] + (c[1] - c[0]) * 0.03, 0.40, (0.5, 0.5, 0.52), 10, rough=0.3, metal=1.0)
            for x, light in ((3.78, (3.0, 2.8, 2.2)), (-3.78, (2.4, 0.10, 0.05))):
                P = np.array([(x, y * 1.05 - 0.35, 1.2), (x, y * 1.05 + 0.35, 1.2), (x, y * 1.05 + 0.35, 1.6), (x, y * 1.05 - 0.35, 1.6)])
                self.quad(self.turned(P, at, turn), np.array(light) * lamps if lamps else np.array(light) * 0.25, pattern=255 if lamps else 0, rough=0.2)

    def tree(self, at, h, color=(0.09, 0.20, 0.035), kind="round"):
        """kind: round, fir, palm"""
        x, y, z = at
        wood = (0.13, 0.08, 0.045)
        if kind == "fir":
            self.cylinder(at, h * 0.035, h * 0.2, wood, 8, pattern=3)
            for k in range(5):
                self.cone((x, y, z + h * (0.12 + 0.17 * k)), h * (0.25 - 0.042 * k), h * 0.30, np.array(color) * (0.8 + 0.09 * k), 14, pattern=21, rough=0.9)
        elif kind == "palm":
            lean, a = self.rng.uniform(0.05, 0.16) * h, self.rng.uniform(0, 6.28)
            dot = [np.array((x + lean * t * t * math.cos(a), y + lean * t * t * math.sin(a), z + h * t)) for t in np.linspace(0, 1, 7)]
            for p, q in zip(dot, dot[1:]):
                self.bar(p, q + (q - p) * 0.05, h * 0.028, (0.24, 0.16, 0.09), 8, pattern=3)
            for i in range(9):
                b, w = a + i * 2 * math.pi / 9 + self.rng.uniform(-0.2, 0.2), h * 0.055
                d, n = np.array((math.cos(b), math.sin(b), 0)), np.array((-math.sin(b), math.cos(b), 0))
                line = [dot[-1] + d * h * 0.44 * t + (0, 0, h * (0.16 * t - 0.42 * t * t)) for t in np.linspace(0, 1, 6)]
                for j in range(5):
                    u, v = w * math.sin(math.pi * (0.12 + 0.85 * j / 5)), w * math.sin(math.pi * (0.12 + 0.85 * (j + 1) / 5)) * (j < 4)
                    self.quad([line[j] - n * u, line[j + 1] - n * v, line[j + 1] + n * v + (0, 0, 0.01), line[j] + n * u], np.array(color) * self.rng.uniform(0.85, 1.25), pattern=21, rough=0.6)
        else:
            self.cylinder(at, h * 0.035, h * 0.5, wood, 8, r2=h * 0.02, pattern=3)
            for _ in range(5):
                d = self.rng.normal(size=3) * (0.13, 0.13, 0.09) * h
                self.ball((x + d[0], y + d[1], z + 0.68 * h + d[2]), h * self.rng.uniform(0.17, 0.24), np.array(color) * self.rng.uniform(0.8, 1.25), 14, bumps=0.22, pattern=21, rough=0.9)

    def sky_ball(self):
        """The sky all around (extent has to be 4000). Its colours are in worlds.py"""
        self.ball((0, 0, 0), 3800, (0, 0, 0), 32, pattern=254)