"""An island of fire at golden dusk: a big volcano over a lake of lava with a stone bridge, a lava fall between columns of basalt with a rope bridge, spires of black rock, and the open sea on the side of the sun"""
import math

import numpy as np

from build3d import Builder

D = math.pi / 180
VOLCANO, HIGH, WIDE = np.array((-2000.0, 281.0)), 365.0, 1050.0                         # its middle, height, radius of its foot. The middle is written in light_programs.py too (pattern 30)
LAKE = (172 * D, 350.0, 125.0, 72.0)                                                       # the lake of lava: direction, distance, half its width across and along
FALL = -42 * D                                                                             # direction of the lava fall
STREAMS = [(172, 400, 1100, 20, 9, 0.0), (139, 285, 1100, 9, 11, 1.7), (205, 300, 1100, 8, 10, 0.6), (-42, 268, 1100, 15, 8, 2.4), (250, 276, 1100, 10, 14, 4.0), (-76, 330, 1100, 7, 10, 3.0)]      # direction, from, to, half width, how far it bends, where the bends begin
WOOD, IRON, STONE = (0.23, 0.125, 0.06), (0.05, 0.05, 0.055), (0.30, 0.235, 0.19)
step = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
off = lambda a, b: (np.asarray(a) - b + math.pi) % (2 * math.pi) - math.pi                 # difference of two directions
at = lambda a, r, z=0.0: np.array((r * math.cos(a), r * math.sin(a), z))


def noise(x, y, seed=0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    i, j = np.floor(x), np.floor(y)
    f, g = x - i, y - j
    f, g = f * f * (3 - 2 * f), g * g * (3 - 2 * g)
    h = lambda a, b: np.modf(np.abs(np.sin(a * 127.1 + b * 311.7 + seed * 74.7) * 43758.5453))[0]
    return (h(i, j) * (1 - f) + h(i + 1, j) * f) * (1 - g) + (h(i, j + 1) * (1 - f) + h(i + 1, j + 1) * f) * g


def cloud(x, y, seed=0, n=5):
    return sum(noise(x * 2.0 ** k, y * 2.0 ** k, seed + k) * 0.5 ** (k + 1) for k in range(n)) / (1 - 0.5 ** n)


def ridged(x, y, seed=0, n=4):
    return sum((1 - np.abs(2 * noise(x * 2.0 ** k, y * 2.0 ** k, seed + k) - 1)) ** 2 * 0.5 ** (k + 1) for k in range(n)) / (1 - 0.5 ** n)


def lava_at(a, r):
    """How far it is to the nearest lava on the ground (cm, smaller than 0 = in it)"""
    u, v = off(a, LAKE[0]) * np.maximum(r, 1), r - LAKE[1]
    q = np.hypot(u / LAKE[2], v / LAKE[3])
    d = (q - 1) * LAKE[3]
    for deg, lo, hi, wide, bend, start in STREAMS:
        side = np.abs(off(a, deg * D) * r - bend * np.sin(r / 47.0 + start) - 0.5 * bend * np.sin(r / 21.0 + start)) - wide * (1 + 0.25 * np.sin(r / 33.0 + start))
        d = np.minimum(d, np.maximum(side, np.maximum(lo - r, r - hi)))
    return d


sea = lambda a: 1 - step(30 * D, 46 * D, np.abs(off(a, 62 * D)))                           # 1 = this way lies the sea
shore = lambda a: 415 + 26 * np.sin(5 * a) + 12 * np.sin(13 * a + 1)                         # and here it begins (also in light_programs.py)
slope = lambda r: 0.6 + 0.045 * np.maximum(r - 275, 0) + 0.00012 * np.maximum(r - 275, 0) ** 2 # the height of the lava on its way to the board


def land(a, r):
    x, y, s = r * np.cos(a), r * np.sin(a), sea(a)
    out = np.clip((r - 262) / 90, 0, 1)
    view = step(11 * D, 33 * D, np.abs(off(a, 172 * D)))                                    # low where the volcano is seen
    hill = ridged(x / 210, y / 210, 3) * np.clip((r - 262) / 700, 0, 1) * (16 + 113 * view) + out * (3 + 9 * cloud(x / 42, y / 42, 9))
    cliff = 92 * step(556, 572, r) * (1 - step(17 * D, 27 * D, np.abs(off(a, FALL)))) * (1 - 0.55 * step(640, 950, r))   # the wall the lava falls from
    z = (slope(r) + hill) * (1 - s) + s * (1.5 * out * cloud(x / 30, y / 30, 5) - 40 * step(-22, 40, r - shore(a)))
    d = lava_at(a, r)
    z = slope(r) + (z - slope(r)) * step(-2, 26, d) + (1.8 * np.exp(-((d - 7) / 5) ** 2)) * out + cliff * (0.9 + 0.1 * noise(x / 20, y / 20))
    return np.where(r < 258, -1.5, z) - 1.5 * (1 - step(256, 275, r))


def polar(b, m, angles, radii, height, color, **k):
    """Ground as rings around a middle m, with fine steps where it is near"""
    r, a = np.meshgrid(radii, angles, indexing="ij")
    x, y, z = m[0] + r * np.cos(a), m[1] + r * np.sin(a), height(a, r)
    P = np.stack([x, y, z], 2)
    N = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
    N[:, 0] = N[:, -1] = N[:, 0] + N[:, -1]
    n, g = len(angles), np.arange((len(radii) - 1) * len(angles)).reshape(-1, len(angles))[:, :-1].ravel()
    b.add(P.reshape(-1, 3), N.reshape(-1, 3), np.concatenate([np.stack([g, g + n, g + n + 1], 1), np.stack([g, g + n + 1, g + 1], 1)]), color(a, r, z).reshape(-1, 3), shade=np.clip(0.75 + 0.25 * N.reshape(-1, 3)[:, 2] / np.linalg.norm(N.reshape(-1, 3), axis=1), 0, 1), **k)


def coded(red, away, green, unit):
    """What pattern 30 reads from the colour: how red the rock is, how far the lava is, how green it is"""
    return np.stack([np.clip(red, 0, 1), np.clip(0.5 + away / unit, 0, 1), np.clip(green, 0, 1)], 2) ** 2


def spire(b, p, h, wide, lean=(0, 0), n=16, id=0, red=0.12):
    """A needle of rock with ledges and grooves"""
    r, m = b.rng, 13
    t, a = np.meshgrid(np.linspace(0, 1, m) ** 0.9, np.linspace(0, 2 * math.pi, n + 1), indexing="ij")
    s = r.uniform(0, 50)
    ledge = 0.10 * np.sin(t * r.uniform(14, 22) + s)
    q = wide * ((1 - t) ** 0.72 * (0.95 + ledge) + 0.03) * (0.72 + 0.62 * ridged(np.cos(a) * 1.5 + s, np.sin(a) * 1.5 + t * 1.3 + s, 4, 3))
    P = np.stack([p[0] + q * np.cos(a) + lean[0] * t ** 1.5 * h, p[1] + q * np.sin(a) + lean[1] * t ** 1.5 * h, p[2] - 4 + (h + 4) * t * (1 - 0.0 * a)], 2)
    N = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    N[:, 0] = N[:, -1] = N[:, 0] + N[:, -1]
    g = np.arange((m - 1) * (n + 1)).reshape(m - 1, n + 1)[:, :-1].ravel()
    c = coded(red + 0.35 * (1 - t), np.full_like(t, 90.0), 0 * t, 180.0)
    b.add(P.reshape(-1, 3), N.reshape(-1, 3), np.concatenate([np.stack([g, g + 1, g + n + 2], 1), np.stack([g, g + n + 2, g + n + 1], 1)]), c.reshape(-1, 3), pattern=30, id=id, rough=0.85, shade=(0.6 + 0.4 * t).reshape(-1))


def ledge(x, y, r):
    """The lowest ground under something round: so nothing hangs in the air on a slope"""
    q = np.arange(9) * math.pi / 4
    u, v = x + r * np.cos(q) * (q < 6.2), y + r * np.sin(q) * (q < 6.2)
    return float(land(np.arctan2(v, u), np.hypot(u, v)).min())


def stand(b, a, q, h, wide, lean, n, **k):
    """A needle on the ground, but not in the middle of the columns"""
    if any(abs(float(off(a, deg * D))) * q < half + wide and lo - wide < q < hi + wide for deg, lo, hi, half in ((112, 290, 415, 105), (12, 320, 435, 105), (226, 290, 390, 80), (268, 460, 560, 155))):
        return
    x, y = at(a, q)[:2]
    z, top = ledge(x, y, wide * 1.15), float(land(a, q))
    spire(b, (x, y, z), h + (top - z) * 0.8, wide, lean, n, **k)


def column(b, x, y, z, h, r, tone):
    """One column of basalt with six sides; its top is a little slanted"""
    a = np.arange(7) * math.pi / 3 + 0.26
    c, s = x + r * np.cos(a), y + r * np.sin(a)
    tilt = b.rng.uniform(-0.12, 0.12, 2)
    top = z + h + tilt[0] * (c - x) + tilt[1] * (s - y)
    for i in range(6):
        b.quad([(c[i], s[i], z - 3), (c[i + 1], s[i + 1], z - 3), (c[i + 1], s[i + 1], top[i + 1]), (c[i], s[i], top[i])], np.array((0.088, 0.074, 0.074)) * tone, pattern=22, rough=0.7)
    b.add(np.stack([c[:6], s[:6], top[:6]], 1), np.tile((-tilt[0], -tilt[1], 1), (6, 1)), [(0, i, i + 1) for i in range(1, 5)], np.array((0.24, 0.19, 0.145)) * tone, pattern=3, rough=0.75, shade=1.0)


def columns(b, a, r, nu, nv, size, high):
    """A field of them: nu across, nv behind each other; high(u, v) = height, u -1 to 1, v 0 to 1"""
    c, s = math.cos(a), math.sin(a)
    for j in range(nv):
        for i in range(nu):
            u, v = (i + 0.5 * (j % 2) - nu / 2 + 0.25) * size * 1.74, j * size * 1.51
            h = high(2 * (i + 0.5) / nu - 1, j / max(nv - 1, 1))
            if h > 17:
                x, y = c * (r + v) - s * u, s * (r + v) + c * u
                q, w = math.hypot(x, y), math.atan2(y, x)
                if q < 254 or float(lava_at(w, q)) < size:
                    continue
                column(b, x, y, max(ledge(x, y, size), 0) - 1, h * b.rng.uniform(0.86, 1.12), size * 0.985, b.rng.uniform(0.8, 1.2))


def lantern(b, p, big=1.0):
    p = np.asarray(p, float)
    b.box(p, (1.9 * big, 1.9 * big, 0.4 * big), IRON, 0, rough=0.4, metal=1.0, bottom=True)
    b.box(p + (0, 0, 0.4 * big), (1.4 * big, 1.4 * big, 1.9 * big), (4.2, 2.3, 0.75), 0, pattern=255)
    b.cone(p + (0, 0, 2.3 * big), 1.6 * big, 1.2 * big, IRON, 8, rough=0.4, metal=1.0)


def stone_bridge(b):
    """Five arches of blocks over the lake"""
    a, dist, half, _ = LAKE
    e, t_ = at(a, 1), np.array((-math.sin(a), math.cos(a), 0))
    m, half, n = e * (dist - 12), half + 16, 60
    u = np.linspace(-half, half, n + 1)
    top = 15 + 23 * (1 - (u / half) ** 2)
    k = (u / half * 0.5 + 0.5) * 5
    f = np.abs(k - np.floor(np.clip(k, 0, 4.9999)) - 0.5) * 2 / 0.80
    low = np.where(f < 1, (top - 6.5) * np.sqrt(np.clip(1 - f ** 2.4, 0, 1)), -3)
    where = lambda i, w, z: m + t_ * u[i] + e * w + (0, 0, z)
    r = b.rng
    for i in range(n):
        for side in (-7.5, 7.5):
            lo, hi = (low[i], low[i + 1]), (top[i], top[i + 1])
            rows = max(int((max(hi) - min(lo)) / 4.2), 1)
            for j in range(rows):
                z = [lo[q] + (hi[q] - lo[q]) * (j + d) / rows for q, d in ((0, 0), (1, 0), (1, 1), (0, 1))]
                P = [where(i, side, z[0]), where(i + 1, side, z[1]), where(i + 1, side, z[2]), where(i, side, z[3])]
                b.quad(P if side < 0 else P[::-1], np.array(STONE) * r.uniform(0.66, 1.18), pattern=4, rough=0.85, shade=0.9)
        b.quad([where(i, -7.5, low[i]), where(i, 7.5, low[i]), where(i + 1, 7.5, low[i + 1]), where(i + 1, -7.5, low[i + 1])], np.array(STONE) * 0.7, pattern=4, rough=0.9, shade=0.7)
        b.quad([where(i, -7.5, top[i]), where(i + 1, -7.5, top[i + 1]), where(i + 1, 7.5, top[i + 1]), where(i, 7.5, top[i])], np.array(STONE) * 1.1, pattern=4, rough=0.9)
        for side in (-7.1, 7.1):                                                              # the wall along the way: every second block higher
            h = 3.0 if i % 2 else 4.4
            p = m + t_ * (u[i] + u[i + 1]) / 2 + e * side
            b.box((p[0], p[1], (top[i] + top[i + 1]) / 2 - 0.6), (half * 2 / n * 0.97, 1.9, h), np.array(STONE) * r.uniform(0.85, 1.3), a + math.pi / 2, pattern=4, rough=0.85)
    for q in range(6):                                                                       # pillars with lanterns
        i = q * n // 5
        for side in (-8, 8):
            p = where(i, side, 0)
            b.box((p[0], p[1], -2), (5.2, 4.6, top[i] + 8), np.array(STONE) * 0.9, a + math.pi / 2, pattern=4, rough=0.85)
            b.box((p[0], p[1], top[i] + 6), (6.4, 5.8, 1.3), np.array(STONE) * 1.25, a + math.pi / 2, pattern=4, rough=0.85, bottom=True)
            lantern(b, (p[0], p[1], top[i] + 7.3), 1.5)
            if side < 0 and 0 < q < 5:                                                        # a banner on every pillar
                g = where(i, -10.6, 0)
                for j in range(6):
                    lo, hi = top[i] + 3 - 3.1 * (j + 1), top[i] + 3 - 3.1 * j
                    v = 3.0 if j == 5 else 0.0
                    for s in (-1, 1):                                                         # with a swallow tail
                        A = [g + (0, 0, lo + v), g + t_ * s * 2.7 + (0, 0, lo), g + t_ * s * 2.7 + (0, 0, hi), g + (0, 0, hi)]
                        b.quad(A if s > 0 else A[::-1], (0.02, 0.27, 0.29) if j % 3 else (0.86, 0.78, 0.60), rough=0.75, shade=1.0)
                b.bar(g - t_ * 3.3 + (0, 0, top[i] + 3), g + t_ * 3.3 + (0, 0, top[i] + 3), 0.4, IRON, 6, metal=1.0, rough=0.4)


def rope_bridge(b):
    """Planks on ropes between two pillars of rock, high over the stream below the lava fall"""
    a, dist = FALL, 372.0
    e, t_ = at(a, 1), np.array((-math.sin(a), math.cos(a), 0))
    half, z0, n = 74.0, 47.0, 45
    m = e * dist
    line = lambda u, w, z: m + t_ * u + e * w + (0, 0, z0 - 15 * (1 - (u / half) ** 2) + z)
    for s in (-1, 1):
        for k, (h, w) in enumerate(((z0 + 1, 21), (z0 - 14, 17), (z0 - 30, 14))):               # what carries it: columns of basalt that stand close together
            for j in range(7 if k == 0 else 9):
                q = j * (2 * math.pi / (6 if k == 0 else 9))
                rr = 0 if j == 6 and k == 0 else 11.5 + 12 * k
                x, y = (m + t_ * s * (half + 16) + e * rr * math.sin(q) + t_ * rr * math.cos(q))[:2]
                if float(lava_at(math.atan2(y, x), math.hypot(x, y))) > -2:
                    column(b, x, y, 0, h * b.rng.uniform(0.90, 1.0) if k else h, 6.8, b.rng.uniform(0.8, 1.2))
        for w in (-5, 5):                                                                    # posts
            p = line(s * (half + 3), w, 0)
            b.bar(p - (0, 0, 3), p + (0, 0, 12), 0.95, WOOD, 8, pattern=3)
            b.bar(p + (0, 0, 10.5), p + t_ * s * 15 - (0, 0, 1), 0.25, (0.46, 0.34, 0.19), 5, pattern=3)
        p = line(s * (half + 3), 0, 13)
        b.bar(p - e * 7, p + e * 7, 0.8, WOOD, 8, pattern=3)
        lantern(b, p - e * 6.8 - (0, 0, 5.4), 1.5)
    u = np.linspace(-half - 3, half + 3, n + 1)
    for i in range(n):
        if i not in (13, 30):                                                                # two planks are gone
            p = line((u[i] + u[i + 1]) / 2, 0, 0)
            tilt = b.rng.uniform(-0.25, 0.25)
            plank(b, p + (0, 0, tilt), t_, e, 2.5, 11, 0.6, np.array(WOOD) * b.rng.uniform(0.7, 1.5))
        for w in (-5, 5):
            b.bar(line(u[i], w, 0), line(u[i + 1], w, 0), 0.34, (0.46, 0.34, 0.19), 5, pattern=3)
            up = lambda q: 10.5 - 1.6 * (1 - (q / half) ** 2)
            b.bar(line(u[i], w, up(u[i])), line(u[i + 1], w, up(u[i + 1])), 0.34, (0.46, 0.34, 0.19), 5, pattern=3)
            if i % 3 == 0:
                b.bar(line(u[i], w, 0), line(u[i], w, up(u[i])), 0.2, (0.46, 0.34, 0.19), 5, pattern=3)


def plank(b, p, along, across, wide, long, thick, color):
    c = lambda i, j, k: p + along * i * wide / 2 + across * j * long / 2 + np.array((0, 0, k * thick / 2))
    for f in ([(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)], [(-1, 1, -1), (1, 1, -1), (1, -1, -1), (-1, -1, -1)], [(-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)], [(1, 1, -1), (-1, 1, -1), (-1, 1, 1), (1, 1, 1)], [(1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)], [(-1, 1, -1), (-1, -1, -1), (-1, -1, 1), (-1, 1, 1)]):
        P = [c(*q) for q in f]
        n = np.cross(P[1] - P[0], P[3] - P[0])
        mid = sum(P) / 4 - p
        b.quad(P if n @ mid > 0 else P[::-1], color, pattern=3, rough=0.85, shade=0.9)


def lava_fall(b):
    """The curtain that falls over the edge of the wall, thicker in the middle"""
    a = FALL
    t_ = np.array((-math.sin(a), math.cos(a), 0))
    mid = (STREAMS[3][4] * math.sin(566 / 47.0 + 2.4) + 0.5 * STREAMS[3][4] * math.sin(566 / 21.0 + 2.4))
    way = [(640, 106), (600, 104), (572, 101.5), (561, 97), (555, 86), (551, 66), (548, 42), (545, 24), (538, 14.5), (524, 12.6)]
    s = np.linspace(-1, 1, 17)
    P = np.array([[at(a, r, z) + t_ * (mid + q * (21 + 7 * k / 9)) - at(a, 1) * 5 * (1 - q * q) - (0, 0, 3.5 * abs(q) ** 3) + at(a, 1) * 1.6 * math.sin(q * 9 + k * 0.3) for q in s] for k, (r, z) in enumerate(way)])
    N = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    n = len(s)
    g = np.arange((len(way) - 1) * n).reshape(-1, n)[:, :-1].ravel()
    b.add(P.reshape(-1, 3), N.reshape(-1, 3), np.concatenate([np.stack([g, g + 1, g + n + 1], 1), np.stack([g, g + n + 1, g + n], 1)]), (0.05, 0.03, 0.02), pattern=31, id=0, rough=0.9)


def warning(b, a, r, sign, turn=0.0):
    """A board on two posts: a yellow triangle with a black border and a picture in it"""
    p, back = at(a, r), at(a, 1)
    t_ = np.array((math.sin(a + turn), -math.cos(a + turn), 0))                                # to the right of who looks at it from the board
    front = np.array((-math.cos(a + turn), -math.sin(a + turn), 0))
    for s in (-1, 1):
        q = p + t_ * s * 4.6 - front * 0.8
        b.bar(q - (0, 0, 3), q + (0, 0, 13 if s > 0 else 12), 0.8, WOOD, 8, pattern=3)
    for z in (4.2, 7.2):
        b.bar(p - t_ * 6 - front * 0.2 + (0, 0, z), p + t_ * 6 - front * 0.2 + (0, 0, z + 0.4), 0.55, np.array(WOOD) * 1.3, 8, pattern=3)
    O = lambda x, z, k=0.0: p + t_ * x + front * (0.6 + 0.12 * k) + (0, 0, z)

    def shape(q, color, k, **kw):
        P = np.array([O(x, z, k) for x, z in q])
        c = P.mean(0)
        P = np.vstack([c, P, P[:1]])
        b.add(P, np.tile(front, (len(P), 1)), [(0, i + 1, i + 2) for i in range(len(q))], color, rough=0.45, shade=1.0, **kw)

    def tri(size):
        c = [(size * math.cos(q), 14.5 + size * math.sin(q)) for q in (-math.pi / 6, math.pi / 2, math.pi * 7 / 6)]
        out = []
        for i in range(3):                                                                   # round corners
            u, v, w = np.array(c[i - 1]), np.array(c[i]), np.array(c[(i + 1) % 3])
            e, f = v + (u - v) * 0.13, v + (w - v) * 0.13
            out += [tuple(e * (1 - q) ** 2 + 2 * v * q * (1 - q) + f * q * q) for q in np.linspace(0, 1, 5)]
        return out
    black, yellow = (0.015, 0.014, 0.014), (0.86, 0.52, 0.03)
    shape(tri(11.0), black, 0)
    b.add(np.array([O(x, z, -5) for x, z in tri(11.0)]), np.tile(-front, (15, 1)), [(0, i, i + 1) for i in range(1, 14)], IRON, rough=0.5)
    shape(tri(9.3), yellow, 1)
    if sign == 0:                                                                            # the mountain throws lava
        shape([(-5.2, 11), (5.2, 11), (1.6, 16.3), (0.6, 15.5), (-0.5, 16.3), (-1.6, 15.7)], black, 2)
        for x, z, s in ((0, 18.7, 0.85), (-2.1, 17.8, 0.6), (2.0, 18.0, 0.6)):
            shape([(x + s * math.cos(q), z + s * math.sin(q) * 1.3) for q in np.linspace(0, 2 * math.pi, 11)[:-1]], black, 2)
    elif sign == 1:                                                                          # a flame
        shape([(0, 10.8), (2.4, 11.4), (3.2, 13.4), (2.6, 15.2), (1.7, 14.6), (1.2, 17.2), (-0.4, 20.2), (-0.9, 17.0), (-2.3, 15.3), (-3.1, 13.2), (-2.2, 11.4)], black, 2)
        shape([(0, 11.4), (1.2, 12.2), (1.1, 13.6), (0, 15.6), (-1.1, 13.8), (-1.2, 12.3)], yellow, 3)
    else:                                                                                    # stones that fall down a slope
        shape([(-5.4, 10.9), (4.6, 10.9), (-3.6, 16.6)], black, 2)
        for x, z, s in ((0.2, 17.0, 1.15), (2.8, 14.9, 0.9), (4.2, 12.6, 0.65)):
            shape([(x + s * math.cos(q), z + s * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 8)[:-1]], black, 2)


def lookout(b, a, r):
    """A wooden tower with a roof, a ladder and a lantern"""
    p, h = at(a, r, max(ledge(*at(a, r)[:2], 14), 0)), 62.0
    c, s = math.cos(a), math.sin(a)
    q = lambda u, v, z: p + (c * u - s * v, s * u + c * v, z)
    for u in (-1, 1):
        for v in (-1, 1):
            b.bar(q(u * 13, v * 13, -3), q(u * 9, v * 9, h), 1.3, WOOD, 8, pattern=3)
            b.bar(q(u * 10, v * 10, h), q(u * 10, v * 10, h + 21), 0.9, WOOD, 8, pattern=3)
    for k in range(3):
        z0, z1 = h * k / 3 + 2, h * (k + 1) / 3
        w0, w1 = 13 - 4 * z0 / h, 13 - 4 * z1 / h
        for u, v, x, y in ((-1, -1, -1, 1), (-1, 1, 1, 1), (1, 1, 1, -1), (1, -1, -1, -1)):
            b.bar(q(u * w0, v * w0, z0), q(x * w1, y * w1, z1), 0.6, np.array(WOOD) * 1.2, 6, pattern=3)
            b.bar(q(u * w1, v * w1, z1), q(x * w1, y * w1, z1), 0.7, WOOD, 6, pattern=3)
    for i in range(9):
        b.box(q(0, -12 + 3 * i, h), (27, 2.8, 1), np.array(WOOD) * b.rng.uniform(0.9, 1.6), a, pattern=3, bottom=True)
    for z in (4, 8):
        for u, v, x, y in ((-1, -1, -1, 1), (-1, 1, 1, 1), (1, 1, 1, -1), (1, -1, -1, -1)):
            b.bar(q(u * 12, v * 12, h + z), q(x * 12, y * 12, h + z), 0.5, np.array(WOOD) * 1.3, 6, pattern=3)
    n = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    for i in range(4):
        u, v = n[i], n[(i + 1) % 4]
        A, B = (u[0] - v[0], u[1] - v[1]), (u[0] + v[0], u[1] + v[1])
        for k in range(4):                                                                   # the roof: boards that lie over each other
            f, g = 17 * (1 - k / 4), 17 * (1 - (k + 1) / 4)
            z = h + 20 + 3.4 * k
            b.quad([q(A[0] * f, A[1] * f, z), q(B[0] * f, B[1] * f, z), q(B[0] * g, B[1] * g, z + 4.4), q(A[0] * g, A[1] * g, z + 4.4)], np.array((0.36, 0.075, 0.035)) * (0.8 + 0.15 * k), pattern=3, rough=0.8)
    for k in range(17):
        z = 2 + k * h / 17
        b.bar(q(-14.5 + 3.5 * z / h, -3, z), q(-14.5 + 3.5 * z / h, 3, z), 0.4, np.array(WOOD) * 1.4, 6, pattern=3)
    for v in (-3, 3):
        b.bar(q(-15, v, 0), q(-11, v, h + 4), 0.5, WOOD, 6, pattern=3)
    lantern(b, q(0, 0, h + 12), 2.4)
    b.bar(q(0, 0, h + 32), q(0, 0, h + 50), 0.45, WOOD, 6)
    way = np.linspace(0, 1, 9)                                                                 # a long pennant in the wind
    for k in range(8):
        w = lambda t: q(0, 22 * t, h + 47 + 1.4 * math.sin(7 * t)) + at(a, 2.0 * math.sin(6 * t) * t)
        d = lambda t: np.array((0, 0, 3.6 * (1 - t) + 0.1))
        b.quad([w(way[k]) - d(way[k]), w(way[k + 1]) - d(way[k + 1]), w(way[k + 1]) + d(way[k + 1]), w(way[k]) + d(way[k])], (0.75, 0.10, 0.02) if k % 4 < 2 else (0.80, 0.72, 0.55), rough=0.7, shade=1.0)


def volcano(far):
    m = VOLCANO
    front = math.atan2(-m[1], -m[0])                                                          # from its middle to the board
    ways = [(0.02, 34, 0.0), (0.36, 20, 1.3), (-0.33, 24, 2.2), (0.86, 17, 0.5), (-0.80, 18, 3.3), (1.75, 18, 2.0), (-1.7, 18, 4.0)]

    def near_lava(a, r):
        d = np.full(np.shape(r), 1e3)
        for k, (w, wide, s) in enumerate(ways):
            for branch in (0, 1):
                turn = w + (0.055 * np.sin(r / 105 + s) + 0.03 * np.sin(r / 43 + 2 * s)) * step(120, 420, r) + branch * (0.17 if k % 2 else -0.17) * step(430 + 60 * (k % 3), 900, r)
                last = 1300 if k == 0 and not branch else 1000 - 90 * k - 160 * branch
                d = np.minimum(d, np.maximum(np.abs(off(a, front + turn)) * r - wide * (0.75 + 0.25 * np.sin(r / 70 + s)) * (1 if branch == 0 else 0.6) * (1 - 0.6 * step(last - 300, last, r)), r - last))
        return np.minimum(d, r - 104)                                                         # and the crater itself

    def height(a, r):
        x, y = r * np.cos(a), r * np.sin(a)
        z = HIGH * (0.24 * (1 - np.clip(r / WIDE, 0, 1)) + 0.76 * (1 - np.clip(r / WIDE, 0, 1)) ** 1.9) * 1.30
        rim = HIGH * (1 + 0.10 * (cloud(np.cos(a) * 2.2 + 5, np.sin(a) * 2.2, 2) - 0.5) * 2) - 42 * np.exp(-(off(a, front) / 0.34) ** 2)
        z = np.minimum(z, rim + 1.5 * np.maximum(r - 128, 0))
        z = np.where(r < 128, np.minimum(z, rim) - 60 * (1 - step(88, 128, r)), z)
        groove = ridged(np.cos(a) * 5.5 + r / 900, np.sin(a) * 5.5 + r / 900, 7, 4) - 0.45
        z = z + groove * 62 * step(120, 420, r) * (1 - 0.45 * step(700, 1300, r)) + 16 * (cloud(x / 60, y / 60, 4) - 0.5) * step(110, 200, r)
        d = near_lava(a, r)
        return z - 9 * (1 - step(-6, 26, d)) * step(135, 200, r) + 6 * np.exp(-((d - 24) / 14) ** 2) * step(135, 200, r) - 40 * step(860, 1050, r)

    radii = np.concatenate([np.linspace(0, 128, 12), np.linspace(134, 650, 50), np.linspace(664, WIDE, 24)])
    turned = front + math.pi + np.concatenate([np.linspace(0, math.pi * 0.55, 30)[:-1], np.linspace(math.pi * 0.55, math.pi * 1.45, 270)[:-1], np.linspace(math.pi * 1.45, 2 * math.pi, 30)])
    polar(far, m, turned, radii, height, lambda a, r, z: coded(0.05 + 0.75 * cloud(np.cos(a) * 3 + r / 260, np.sin(a) * 3, 6) * (0.25 + 0.75 * z / HIGH), near_lava(a, r), 0 * r, 260.0), pattern=30, id=1, rough=0.9)
    # smoke: solid puffs that lean with the wind, and lava that is thrown up
    r, wind = far.rng, np.array((0.16, 0.98))
    for k in range(84):
        t = (k / 83) ** 1.1
        size = 34 + 165 * t
        p = np.append(m + wind * 1150 * t ** 1.35, HIGH + 12 + 560 * t ** 0.72) + np.clip(r.normal(size=3), -1.7, 1.7) * (0.62, 0.62, 0.46) * size
        far.ball(p, size * r.uniform(0.36, 0.78), np.array((0.036, 0.034, 0.038)) * r.uniform(0.75, 1.3), 14, squash=0.88, bumps=0.24, pattern=31, id=2, rough=1.0, shade=1.0)
    far.ball(np.append(m, HIGH - 62), 74, (4.4, 1.35, 0.13), 20, squash=0.55, bumps=0.25, pattern=255)
    for k in range(26):                                                                      # drops on their way up and down again, smaller and darker the longer they fly
        a, v, up = r.uniform(0, 2 * math.pi), r.uniform(20, 120), r.uniform(75, 185)
        for t in np.arange(0.25 + 0.1 * r.random(), r.uniform(0.7, 1.75), 0.17):
            p = np.append(m, HIGH - 25) + (v * t * math.cos(a), v * t * math.sin(a), up * (1.6 * t - 0.95 * t * t))
            far.ball(p, (10.5 - 4.6 * t) * r.uniform(0.7, 1.2), np.array((5.2, 1.75, 0.20)) * (1.05 - 0.36 * t) * (1, 1 - 0.25 * t, 1), 6, squash=1.25, pattern=255)


def build(night=False):
    sky, ground = (0.23, 0.29, 0.37), (0.21, 0.115, 0.07)
    b, far = Builder(1000, tuple(1.6 * q for q in sky), tuple(1.5 * q for q in ground), 11), Builder(4000, sky, ground, 12)
    r = b.rng
    radii = 254 * (1000 / 254) ** np.linspace(0, 1, 74)
    polar(b, (0, 0), np.linspace(0, 2 * math.pi, 421), radii, land, lambda a, q, z: coded(cloud(q * np.cos(a) / 130, q * np.sin(a) / 130, 21) * 1.1 - 0.32, lava_at(a, q), sea(a) * step(270, 330, q) * step(0.35, 0.62, cloud(q * np.cos(a) / 60, q * np.sin(a) / 60, 31)), 60.0), pattern=30, id=0, rough=0.88)
    lava_fall(b)
    stone_bridge(b)
    rope_bridge(b)
    # the wall of basalt on both sides of the lava fall, and steps of it at other places
    c = at(FALL, 1)
    for s in (-1, 1):
        for row in range(4):
            for i in range(15):
                u, q = s * (28 + i * 14.6 + 7.3 * (row % 2)), 556 - 13 * row
                x, y = at(FALL, q)[:2] + np.array((-c[1], c[0])) * u
                w, d = math.atan2(y, x), math.hypot(x, y)
                if row > 1 and i + row * 1.5 > 9 + 3 * math.sin(i * 1.7 + s):
                    continue
                if float(lava_at(w, d)) > 5:
                    column(b, x, y, 6, (112 - 4.2 * i + 12 * math.sin(i * 0.9 + s) - (0, 5, 42, 74)[row]) * r.uniform(0.88, 1.08), 8.3, r.uniform(0.75, 1.2))
    columns(b, 112 * D, 300, 17, 12, 6.9, lambda u, v: 74 * (1 - u * u) * (0.12 + 0.88 * v ** 1.2) + 14 * math.sin(5 * u + 7 * v))
    columns(b, 12 * D, 330, 16, 11, 7.1, lambda u, v: 88 * (1 - (u + 0.25) ** 2) * (0.10 + 0.9 * v) + 12 * math.sin(6 * u + 5 * v))
    columns(b, 226 * D, 300, 14, 10, 6.3, lambda u, v: 60 * (1 - u * u) * (0.15 + 0.85 * v) + 12 * math.sin(4 * u + 6 * v))
    columns(b, 268 * D, 470, 21, 8, 8.4, lambda u, v: 120 * (1 - u * u) * (0.25 + 0.75 * v) + 14 * math.sin(6 * u + 5 * v))
    # spires, some of them on purpose left and right of the volcano
    fixed = [(148, 520, 95, 30), (152, 680, 95, 30), (196.5, 560, 88, 28), (192.5, 720, 105, 32), (128, 430, 90, 26), (215, 470, 105, 34), (-14, 520, 110, 34), (-7, 640, 130, 40), (-68, 560, 130, 38), (238, 560, 140, 42), (284, 400, 85, 26), (290, 620, 140, 44)]
    for deg, q, h, w in fixed:
        stand(b, deg * D, q, h, w, r.uniform(-0.08, 0.08, 2), 22)
        for _ in range(3):                                                                   # smaller ones at its foot
            a, d = deg * D + r.normal() * w * 1.3 / q, q + r.normal() * w * 1.1
            if float(lava_at(a, d)) > 10 and d > 280:
                stand(b, a, d, h * r.uniform(0.25, 0.55), w * r.uniform(0.35, 0.6), r.uniform(-0.12, 0.12, 2), 14)
    for _ in range(210):
        a, q = r.uniform(0, 2 * math.pi), r.uniform(300, 940)
        view = abs(float(off(a, LAKE[0]))) < 15 * D
        if sea(a) < 0.05 and float(lava_at(a, q)) > 16 and not (view and q > 430) and not abs(float(off(a, FALL))) < 22 * D and noise(q * math.cos(a) / 90, q * math.sin(a) / 90, 77) > 0.52:
            h = r.uniform(12, 42) + q * 0.07
            stand(b, a, q, h, h * r.uniform(0.17, 0.28), r.uniform(-0.12, 0.12, 2), 11, red=r.uniform(0.0, 0.45))
    for _ in range(520):                                                                      # loose stones
        a, q = r.uniform(0, 2 * math.pi), 256 + 420 * r.random() ** 1.8
        s = r.uniform(1.2, 4.2) * (1 + q / 500)
        if float(lava_at(a, q)) > s + 2 and q < shore(a) - 20 and (sea(a) < 0.1 or r.random() < 0.3):
            b.ball(at(a, q, max(float(land(a, q)), 0) + s * 0.2), s, np.array((0.13, 0.105, 0.09)) * r.uniform(0.7, 1.5), 10, squash=0.7, bumps=0.35, pattern=22, rough=0.9)
    lookout(b, 98 * D, 430)
    lookout(b, 262 * D, 380)
    for deg, q, sign, turn in ((161, 262, 0, 0.10), (184, 263, 1, -0.12), (-31, 262, 2, 0.1), (-54, 263, 0, -0.1), (28, 268, 1, 0.0), (90, 264, 2, 0.1), (222, 264, 1, 0.1), (262, 264, 0, 0.0)):
        warning(b, deg * D, q, sign, turn)
    # palms on the green side, by the sea
    for _ in range(30):
        a = (62 + 33 * r.uniform(-1, 1)) * D
        q = r.uniform(300, 385)
        if abs(float(off(a, 62 * D))) < 17 * D and r.random() < 0.85:                              # keep the sea in sight
            continue
        b.tree(at(a, q, -0.5), r.uniform(26, 44), np.array((0.09, 0.21, 0.035)) * r.uniform(0.8, 1.2), "palm")
    for _ in range(170):                                                                      # tufts of grass
        a, q = (62 + 36 * r.uniform(-1, 1)) * D, r.uniform(265, 385)
        p, big = at(a, q), r.uniform(1.6, 4)
        for k in range(7):
            w = r.uniform(0, 2 * math.pi)
            d, n = at(w, 1), at(w + math.pi / 2, 0.11 * big)
            b.quad([p - n, p + n, p + d * big * 0.55 + (0, 0, big), p + d * big * 0.55 + (0, 0, big * 1.01)], np.array((0.15, 0.24, 0.04)) * r.uniform(0.7, 1.3), pattern=21, rough=0.8)
    # ---- far away
    volcano(far)

    def country(a, q):
        x, y, s = q * np.cos(a), q * np.sin(a), sea(a)
        wide = 1 - step(900, 1500, np.hypot(x - VOLCANO[0], y - VOLCANO[1]))
        edge = 0.75 + 0.5 * step(0.2, 0.8, noise(a * 3, 0 * a, 8))
        z = 30 + 250 * edge * ridged(x / 760, y / 760, 14, 5) ** 1.3 * step(1150, 2500, q) * (1 - 0.9 * wide)
        return z * (1 - s) - 60 * s - 40 * (1 - step(960, 1060, q))
    polar(far, (0, 0), np.linspace(0, 2 * math.pi, 241), np.linspace(950, 3450, 36), country, lambda a, q, z: coded(0.0 + 0.6 * cloud(q * np.cos(a) / 500, q * np.sin(a) / 500, 41), np.full_like(q, 120.0), 0.25 * (z < 90) * step(0.4, 0.6, cloud(q * np.cos(a) / 300, q * np.sin(a) / 300, 43)), 260.0), pattern=30, id=2, rough=0.95)
    f = far.rng
    for deg, q, h, w in ((38, 1150, 120, 44), (41.5, 1260, 78, 38), (71, 1700, 170, 66), (76, 1500, 95, 48), (31, 1500, 190, 66), (88, 1350, 150, 55), (51, 1350, 44, 30)):      # needles in the sea
        spire(far, at(deg * D, q, -8), h, w, f.uniform(-0.08, 0.08, 2), 26, id=2)
        spire(far, at((deg + 2.2 * f.uniform(0.7, 1)) * D, q * 1.03, -8), h * 0.45, w * 0.55, f.uniform(-0.1, 0.1, 2), 18, id=2)
    far.lathe(at(55 * D, 3000, -5), [(560, 0), (380, 40), (230, 110), (120, 205), (66, 262), (50, 256)], coded(np.full((1, 1), 0.4), np.full((1, 1), 120.0), np.full((1, 1), 0.3), 260.0)[0, 0], 40, pattern=30, id=2, rough=0.95, shade=1.0)
    far.sky_ball()
    glow = [(*at(a, q)[:2], w, c) for a, q, w, c in ((LAKE[0], 345, 95.0, (1.5, 0.42, 0.07)), (FALL, 320, 60.0, (0.9, 0.24, 0.04)), (FALL, 540, 90.0, (1.6, 0.45, 0.07)), (139 * D, 300, 40.0, (0.6, 0.15, 0.03)), (250 * D, 300, 40.0, (0.6, 0.15, 0.03)))]
    return dict(near=b.mesh(), far=far.mesh(), light=np.array(sky), pools=glow)
