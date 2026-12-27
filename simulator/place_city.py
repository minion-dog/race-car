"""Downtown, at the size of the car: a paved square where the board lies, with a landmark on every side.

West (-x) the theatre with its lamps, the corner tower with the green dome, big painted pictures; behind them the glass tower and the tower with the golden point,
south (-y) painted houses with shops, the clock tower at the end of the street, the market hall, east (+x) the railway on its steel bridge with a train, lofts of brick
with fire escapes and water tanks behind it, north the open river with the big bridge, a paddle steamer and the other shore. night=True: the same with its lamps on"""
import math

import numpy as np

from build3d import Builder

BRICK, SAND, CREAM, TEAL, NAVY, OCHRE, ROSE, SAGE = (0.40, 0.105, 0.050), (0.52, 0.36, 0.20), (0.60, 0.485, 0.32), (0.035, 0.235, 0.245), (0.030, 0.085, 0.210), (0.60, 0.275, 0.050), (0.56, 0.170, 0.055), (0.20, 0.30, 0.17)
RED, GOLD, WHITE, ORANGE, GREY, DARK, IRON, COPPER = (0.60, 0.035, 0.022), (0.80, 0.46, 0.06), (0.72, 0.70, 0.64), (0.82, 0.25, 0.02), (0.36, 0.37, 0.38), (0.028, 0.030, 0.036), (0.050, 0.062, 0.070), (0.10, 0.34, 0.27)
CLOTH = [RED, (0.03, 0.17, 0.46), GOLD, (0.04, 0.30, 0.17), ORANGE, (0.02, 0.30, 0.33)]
GREENS = [(0.10, 0.24, 0.035), (0.15, 0.29, 0.04), (0.07, 0.18, 0.035), (0.22, 0.28, 0.04)]
LOFT, STONE, GLASS, PIERS, PAINTED, BANDS, FAR, SHOP = range(8)
CELL = {LOFT: (12, 11), STONE: (8.5, 10), GLASS: (6.5, 8), PIERS: (7, 9.5), PAINTED: (11, 11), BANDS: (9, 9), FAR: (14, 15), SHOP: (13, 13)}


# ---- shapes
def skin(b, P, color, **k):
    """A bent sheet through a net of places P (rows, columns, 3); color: one, or a function of row and column numbers -> (.., 3)"""
    P = np.asarray(P, float)
    N = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    n = N / (np.linalg.norm(N, axis=2)[..., None] + 1e-9)
    pick = lambda A: np.stack([A[:-1, :-1], A[:-1, 1:], A[1:, 1:], A[1:, :-1]], 2).reshape(-1, 3)
    m = (P.shape[0] - 1) * (P.shape[1] - 1)
    i, j = np.mgrid[0:P.shape[0] - 1, 0:P.shape[1] - 1]
    c = np.repeat(color(i, j).reshape(-1, 3), 4, 0) if callable(color) else color
    g = np.arange(m)[:, None] * 4
    b.add(pick(P), pick(n), np.concatenate([g + (0, 1, 2), g + (0, 2, 3)]), c, **k)


def frame(x, y, turn, up=0.0):
    """at(u, d, z): u along the front (to the right for somebody who looks at it), d behind it; the front looks to turn"""
    c, s = math.cos(turn), math.sin(turn)
    return lambda u, d, z: (x - c * d - s * u, y - s * d + c * u, z + up)


def paint(b, P, color, us, vs, pattern=41, id=0, cell=None, **k):
    """A face with four corners (left low, right low, right high, left high) on which the light program paints: us, vs = numbers of its columns and rows there"""
    b.quad(P, color, pattern=pattern, id=id, coat=cell[0] / 25.5 if cell else 0.0, metal=cell[1] / 25.5 if cell else 0.0, **k)
    a = b.v[-1]
    a["pos"][:, 3] = np.round(np.array((us[0], us[1], us[1], us[0])) * 128)
    a["stuff"][:, 0] = np.clip((vs[0], vs[0], vs[1], vs[1]), 0, 255)


def wall(b, A, B, z0, z1, kind, color, seed=0, cell=None, **k):
    """The front of a house from A to B (left to right as it is seen)"""
    cw, ch = cell or CELL[kind]
    w, h = math.hypot(B[0] - A[0], B[1] - A[1]), z1 - z0
    n, m = max(int(round(w / cw)), 1), max(int(round(h / ch)), 1)
    paint(b, [(A[0], A[1], z0), (B[0], B[1], z0), (B[0], B[1], z1), (A[0], A[1], z1)], color, (0, n), (0, m), 40, 32 * kind + int(seed) % 32, (min(w / n, 25.5), min(h / m, 25.5)), **k)


def picture(b, at, u0, u1, z0, z1, id, color=(0, 0, 0), d=0.0, us=(0, 1), vs=(0, 1), **k):
    paint(b, [at(u0, d, z0), at(u1, d, z0), at(u1, d, z1), at(u0, d, z1)], color, us, vs, 41, id, **k)


def block(b, at, u0, u1, d0, d1, z0, z1, kind, color, seed=0, cell=None, roof=GREY, back=True, edge=1.2, trim=None, **k):
    """A house or a storey of one: four fronts, a cornice and a roof with a rim"""
    q = [at(u0, d0, 0), at(u1, d0, 0), at(u1, d1, 0), at(u0, d1, 0)]
    base = at(0, 0, 0)[2]
    for i in range(4 if back else 3):
        i = (0, 1, 3, 2)[i]
        wall(b, q[i], q[(i + 1) % 4], z0 + base, z1 + base, kind, color, seed + i, cell, **k)
    trim = np.minimum(np.array(color) * 1.35 + 0.05, 0.72) if trim is None else trim
    slab(b, at, u0 - edge, u1 + edge, d0 - edge, d1 + edge, z1, z1 + 1.6, trim, bottom=True)
    if edge > 0.6:
        slab(b, at, u0 - edge * 0.5, u1 + edge * 0.5, d0 - edge * 0.5, d1 + edge * 0.5, z1 - 1.2, z1, np.array(trim) * 0.8, bottom=True, top=False)
    b.quad([at(u0, d0, z1 + 1.7), at(u1, d0, z1 + 1.7), at(u1, d1, z1 + 1.7), at(u0, d1, z1 + 1.7)], np.array(roof) * 0.6, pattern=3)


def slab(b, at, u0, u1, d0, d1, z0, z1, color, bottom=False, top=True, **k):
    f = lambda u, d, z: at(u, d, z)
    b.quad([f(u0, d0, z0), f(u1, d0, z0), f(u1, d0, z1), f(u0, d0, z1)], color, **k)
    b.quad([f(u1, d0, z0), f(u1, d1, z0), f(u1, d1, z1), f(u1, d0, z1)], color, **k)
    b.quad([f(u1, d1, z0), f(u0, d1, z0), f(u0, d1, z1), f(u1, d1, z1)], color, **k)
    b.quad([f(u0, d1, z0), f(u0, d0, z0), f(u0, d0, z1), f(u0, d1, z1)], color, **k)
    if top:
        b.quad([f(u0, d0, z1), f(u1, d0, z1), f(u1, d1, z1), f(u0, d1, z1)], color, **k)
    if bottom:
        b.quad([f(u0, d1, z0), f(u1, d1, z0), f(u1, d0, z0), f(u0, d0, z0)], color, **k)


def disc(b, at, n, r, color, parts=12, **k):
    n = np.asarray(n, float)
    u = np.cross(n, (0, 0, 1.0) if abs(n[2]) < 0.9 else (1.0, 0, 0))
    u = u / np.linalg.norm(u)
    w, t = np.cross(n, u), np.linspace(0, 2 * math.pi, parts, endpoint=False)
    b.add(np.vstack([[at], at + r * (np.outer(np.cos(t), u) + np.outer(np.sin(t), w))]), np.tile(n, (parts + 1, 1)), [(0, 1 + i, 1 + (i + 1) % parts) for i in range(parts)], color, **{"rough": 0.5, **k})


def person(b, x, y, z, shirt, turn=0.0, h=3.4):
    r, k = b.rng, h / 3.0
    b.lathe((x, y, z), [(0.40 * k, 0), (0.50 * k, 1.35 * k)], np.array(((0.03, 0.04, 0.09), (0.12, 0.10, 0.08), (0.20, 0.17, 0.13))[r.integers(3)]), 6, turn=turn, squash=1.4)
    b.lathe((x, y, z), [(0.52 * k, 1.3 * k), (0.62 * k, 2.1 * k), (0.2 * k, 2.4 * k)], shirt, 6, turn=turn, squash=1.4)
    b.ball((x, y, z + 2.68 * k), 0.36 * k, ((0.50, 0.29, 0.19), (0.24, 0.13, 0.08), (0.60, 0.38, 0.26))[r.integers(3)], 6)
    c, s = math.cos(turn), math.sin(turn)
    for q in (-1, 1):
        a = np.array((x - s * q * 0.8 * k, y + c * q * 0.8 * k, z + 2.0 * k))
        b.bar(a, a + (c * 0.35 * k, s * 0.35 * k, -0.85 * k), 0.17 * k, shirt, 3)


def flag(b, x, y, z, h, colors, size=1.0, wind=0.5):
    """A pole with a cloth that waves. Slanting halves, so it is the flag of no country"""
    b.cylinder((x, y, z), 0.4 * size, h, WHITE, 6, r2=0.25 * size, rough=0.35)
    b.ball((x, y, z + h + 0.4), 0.7 * size, GOLD, 6, rough=0.3)
    U, V = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 5))
    w, ph = wind + b.rng.uniform(-0.2, 0.2), b.rng.uniform(0, 6)
    side, l, t = 1.8 * size * U ** 0.7 * np.sin(U * 7.5 + ph + V), 15 * size, 9 * size
    P = np.stack([x + math.cos(w) * U * l - math.sin(w) * side, y + math.sin(w) * U * l + math.cos(w) * side, z + h - 0.4 - t * (1 - V) - 2.2 * size * U ** 1.6 + 0.5 * side], 2)
    skin(b, P, lambda i, j: np.where((i * 2 + 1 > j)[..., None], np.array(colors[0]), np.array(colors[1])), rough=0.75, shade=0.95)


def leaves(b, at, r, color, n=10):
    b.ball(at, r, np.array(color) * b.rng.uniform(0.8, 1.25), n, bumps=0.2, pattern=21, rough=0.9)


def tree(b, x, y, z, h, color, lights=0):
    b.cylinder((x, y, z), h * 0.035, h * 0.6, (0.13, 0.08, 0.045), 6, r2=h * 0.02)
    for i in range(4):
        d = np.clip(b.rng.normal(size=3), -1.1, 1.1) * (0.12, 0.12, 0.05) * h
        leaves(b, (x + d[0], y + d[1], z + (0.55 + 0.09 * i) * h + d[2]), h * b.rng.uniform(0.17, 0.25) * (1.15 - 0.1 * i), color)
    for _ in range(lights):
        a, q = b.rng.uniform(0, 6.28), b.rng.uniform(0.5, 0.85)
        b.ball((x + 0.27 * h * math.cos(a), y + 0.27 * h * math.sin(a), z + q * h), 0.35, (4.0, 2.4, 0.9), 4, pattern=255)


def globes(b, p, q, drop, night, step=7.0, r=0.62):
    """A string of lamps from p to q"""
    p, q = np.asarray(p, float), np.asarray(q, float)
    n = max(int(np.linalg.norm(q - p) / step), 3)
    t = np.linspace(0, 1, n + 1)[:, None]
    way = p + (q - p) * t - (0, 0, 1) * (4 * drop * t * (1 - t))
    for i in range(n):
        b.bar(way[i], way[i + 1], 0.10, DARK, 3)
        if i:
            b.ball(way[i] - (0, 0, r + 0.15), r, (5.0, 3.1, 1.25) if night else (0.92, 0.78, 0.48), 6, pattern=255 if night else 0, rough=0.2)


def bunting(b, p, q, drop, colors, step=5.0):
    p, q = np.asarray(p, float), np.asarray(q, float)
    n = max(int(np.linalg.norm(q - p) / step), 3)
    t = np.linspace(0, 1, n + 1)[:, None]
    way = p + (q - p) * t - (0, 0, 1) * (4 * drop * t * (1 - t))
    for i in range(n):
        a, c = way[i] + (way[i + 1] - way[i]) * 0.12, way[i + 1] - (way[i + 1] - way[i]) * 0.12
        b.bar(way[i], way[i + 1], 0.09, DARK, 3)
        low = (a + c) / 2 - (0, 0, 4.6)
        b.add([a, c, low], np.tile(np.cross(c - a, low - a), (3, 1)), [(0, 1, 2)], colors[i % len(colors)], rough=0.7, shade=0.95)


# ---- the parts of a house
def shops(b, at, u0, u1, d, night, z=13.0, wide=26.0, seed=0):
    """A row of shops: windows with things in them, striped awnings, a board and a sign that hangs over the pavement"""
    r, n = b.rng, max(int(round((u1 - u0) / wide)), 1)
    w = (u1 - u0) / n
    for i in range(n):
        a, c, col, icon = u0 + i * w, u0 + (i + 1) * w, np.array(CLOTH[(seed + i) % 6]), (seed * 3 + i) % 10
        wall(b, at(a, d - 0.5, 0), at(c, d - 0.5, 0), 0.0, z, SHOP, col * 0.55 + 0.03, seed + i, (w / 2, z), shade=0.85)
        slab(b, at, a + 0.6, c - 0.6, d - 1.5, d, z - 0.6, z + 3.0, col, rough=0.45, bottom=True)
        slab(b, at, a - 0.7, a + 0.7, d - 1.3, d, 0, z + 3.4, np.array(CREAM) * 0.9, rough=0.7)
        picture(b, at, (a + c) / 2 - 2.2, (a + c) / 2 + 2.2, z - 0.8, z + 3.6, 64 + icon, col * 0.55, d - 1.75)
        for q in (-1, 1):                                            # gold lines instead of letters
            slab(b, at, (a + c) / 2 + q * w * 0.27 - w * 0.12, (a + c) / 2 + q * w * 0.27 + w * 0.12, d - 1.65, d - 1.4, z + 1.0, z + 1.5, np.array(GOLD) * (2.0 if night else 1), pattern=255 if night else 0)
        out, hi, lo = 7.5, z - 1.2, z - 4.6
        m = max(int(w / 3.2), 4)
        style = (seed + i) % 3
        if style < 2:
            paint(b, [at(a + 1, d - out, lo), at(c - 1, d - out, lo), at(c - 1, d - 0.6, hi), at(a + 1, d - 0.6, hi)], col, (0, m), (0, 1), id=6, shade=1.0)
            paint(b, [at(a + 1, d - out, lo - 1.4), at(c - 1, d - out, lo - 1.4), at(c - 1, d - out, lo), at(a + 1, d - out, lo)], col, (0, m), (0, 1), id=6, shade=0.95)
        else:                                                        # a round awning
            t = np.linspace(0, math.pi / 2, 5)
            for k in range(4):
                f = lambda j: (d - 0.6 - (out - 1) * math.sin(t[j]), lo + (hi - lo + 0.6) * math.cos(t[j]))
                (d0, z0), (d1, z1) = f(k + 1), f(k)
                paint(b, [at(a + 2, d0, z0), at(c - 2, d0, z0), at(c - 2, d1, z1), at(a + 2, d1, z1)], col, (0, m), (0, 1), id=6, shade=0.95)
        if i % 2 == 0:                                               # the sign that hangs out
            u = a + 1.0
            b.bar(at(u, d - 0.5, z + 8.2), at(u, d - 7.6, z + 8.2), 0.22, IRON, 4)
            for e, s in ((-0.35, 1), (0.35, -1)):
                P = [at(u + e, d - 1.4, z + 2.4), at(u + e, d - 7.2, z + 2.4), at(u + e, d - 7.2, z + 7.9), at(u + e, d - 1.4, z + 7.9)]
                P = P if s < 0 else [P[1], P[0], P[3], P[2]]
                paint(b, P, np.array(CLOTH[(seed + i + 2) % 6]), (0, 1), (0, 1), id=64 + (icon + 3) % 10)
        if r.random() < 0.6:                                         # boxes with fruit or flowers in front of it
            for k in range(3):
                u = a + w * (0.2 + 0.2 * k)
                slab(b, at, u - 2, u + 2, d - 6.5, d - 3.5, 0, 2.2, (0.30, 0.17, 0.07), pattern=3)
                p = at(u, d - 5, 2.3)
                b.ball(p, 1.7, [(0.75, 0.30, 0.02), (0.62, 0.04, 0.03), (0.75, 0.55, 0.05), (0.16, 0.34, 0.04)][r.integers(4)], 8, squash=0.5, bumps=0.3, pattern=21)


def tank(b, p, s=1.0):
    x, y, z = p
    for i in range(4):
        a = i * math.pi / 2 + 0.6
        b.bar((x + 4.4 * s * math.cos(a), y + 4.4 * s * math.sin(a), z), (x + 3.6 * s * math.cos(a), y + 3.6 * s * math.sin(a), z + 8 * s), 0.4 * s, IRON, 4)
    b.cylinder((x, y, z + 7.6 * s), 5.6 * s, 0.6 * s, DARK, 12)
    b.lathe((x, y, z + 8 * s), [(5.0 * s, 0), (5.2 * s, 5 * s), (5.0 * s, 10 * s)], (0.30, 0.15, 0.07), 12, pattern=3)
    for q in (1.5, 5, 8.5):
        b.lathe((x, y, z + (8 + q) * s), [(5.3 * s, 0), (5.3 * s, 0.35 * s)], IRON, 12)
    b.cone((x, y, z + 18 * s), 5.9 * s, 4.4 * s, (0.13, 0.12, 0.12), 12)


def garden(b, at, u0, u1, d0, d1, z, night):
    """Trees, bushes and parasols on a roof"""
    r = b.rng
    slab(b, at, u0, u1, d0, d0 + 2.6, z, z + 2.6, (0.32, 0.18, 0.08), pattern=3)
    for u in np.arange(u0 + 2, u1, 5.2):
        leaves(b, at(u, d0 + 1.5, z + 3.6), 2.9, GREENS[r.integers(4)], 8)
    for k in range(3):
        u = u0 + (u1 - u0) * (0.2 + 0.3 * k)
        tree(b, *at(u, r.uniform(d0 + 8, d1 - 4), z), r.uniform(13, 18), GREENS[r.integers(4)])
    u, d = u0 + (u1 - u0) * 0.35, d0 + 7
    b.bar(at(u, d, z), at(u, d, z + 8), 0.3, WHITE, 4)
    b.lathe(at(u, d, z + 6.6), [(6, 0), (0, 2.4)], ORANGE, 10, smooth=False, shade=1.0)
    globes(b, at(u0, d0 + 2, z + 10), at(u1, d0 + 2, z + 10), 2.5, night, 5)
    for u in (u0, u1):
        b.bar(at(u, d0 + 2, z), at(u, d0 + 2, z + 10.4), 0.25, DARK, 4)


def roof(b, at, u0, u1, d0, d1, z, what=None):
    """Tanks, chimneys, machines, masts"""
    r = b.rng
    f = lambda: at(r.uniform(u0 + 7, u1 - 7), r.uniform(d0 + 8, d1 - 7), z)
    if what == "tank":
        tank(b, at(u0 + (u1 - u0) * r.uniform(0.25, 0.75), d0 + 9, z), r.uniform(0.95, 1.25))
    for _ in range(2):
        u, d = r.uniform(u0 + 8, u1 - 8), r.uniform(d0 + 9, d1 - 7)
        slab(b, at, u - 4, u + 4, d - 3, d + 3, z, z + r.uniform(4, 7), GREY, rough=0.5)
        b.cylinder(at(u + 1, d, z + 5), 1.6, 2.6, (0.45, 0.46, 0.46), 8, rough=0.4)
    p = np.array(f())
    b.bar(p, p + (0, 0, r.uniform(10, 18)), 0.25, DARK, 4)
    for q in (6, 8):
        b.bar(p + (-2.5, 0, q), p + (2.5, 0, q), 0.14, DARK, 3)


def escape(b, at, u, z0, n, ch, d=0.0, wide=15.0):
    """Balconies of iron with stairs between them"""
    for i in range(n):
        z = z0 + i * ch
        slab(b, at, u - wide / 2, u + wide / 2, d - 4.6, d, z, z + 0.45, IRON, bottom=True)
        for h in (2.0, 3.8):
            b.bar(at(u - wide / 2, d - 4.5, z + h), at(u + wide / 2, d - 4.5, z + h), 0.17, IRON, 3)
            for e in (-1, 1):
                b.bar(at(u + e * wide / 2, d - 4.5, z + h), at(u + e * wide / 2, d, z + h), 0.17, IRON, 3)
        for v in np.linspace(-wide / 2, wide / 2, 8):
            b.bar(at(u + v, d - 4.5, z), at(u + v, d - 4.5, z + 3.8), 0.15, IRON, 3)
        if i:
            e = 1 if i % 2 else -1
            for q in (-3.6, -2.2):
                b.bar(at(u - e * wide * 0.36, d + q, z - ch + 0.4), at(u + e * wide * 0.30, d + q, z), 0.2, IRON, 3)
            for t in np.linspace(0.1, 0.9, 7):
                p = lambda q: at(u - e * wide * 0.36 + e * wide * 0.66 * t, d + q, z - ch + 0.4 + (ch - 0.4) * t)
                b.bar(p(-3.6), p(-2.2), 0.16, IRON, 3)


def board(b, at, u0, u1, z0, z1, id, d, night, legs=True):
    """A big painted picture on its frame, lamps over it"""
    slab(b, at, u0 - 1.2, u1 + 1.2, d + 0.2, d + 2.2, z0 - 1.2, z1 + 1.2, IRON, bottom=True)
    picture(b, at, u0, u1, z0, z1, id, d=d)
    for u in np.linspace(u0 + 4, u1 - 4, 4):
        b.bar(at(u, d + 1, z1 + 1), at(u, d - 4, z1 + 2.6), 0.2, IRON, 3)
        slab(b, at, u - 1.6, u + 1.6, d - 4.8, d - 3.6, z1 + 1.9, z1 + 2.7, (5, 3.6, 1.9) if night else GREY, bottom=True, pattern=255 if night else 0)
        if legs:
            b.bar(at(u, d + 1.5, z0 - 9), at(u, d + 1.5, z0), 0.45, IRON, 4)
            b.bar(at(u, d + 9, z0 - 9), at(u, d + 1.8, z0 + (z1 - z0) * 0.6), 0.35, IRON, 4)


def spire(b, at, u, d, z, r, h, color, n=8, tip=GOLD):
    b.lathe(at(u, d, z), [(r, 0), (r * 0.72, h * 0.10), (r * 0.36, h * 0.34), (r * 0.12, h * 0.66), (0.0, h)], color, n, rough=0.35, metal=0.4)
    b.ball(at(u, d, z + h * 0.66), r * 0.19, tip, 6, rough=0.3)


def rounded(b, x, y, r, z0, z1, kind, color, seed, n=16, cell=None, a0=0.0, a1=2 * math.pi):
    """A round tower of flat windows"""
    a = np.linspace(a0, a1, n + 1)
    for i in range(n):
        p, q = (x + r * math.cos(a[i]), y + r * math.sin(a[i])), (x + r * math.cos(a[i + 1]), y + r * math.sin(a[i + 1]))
        wall(b, p, q, z0, z1, kind, color, seed, cell or (2 * math.pi * r / n, CELL[kind][1]))


# ---- houses that nobody else has
def theatre(b, at, u0, u1, night):
    w, mid, d1 = u1 - u0, (u0 + u1) / 2, 62
    block(b, at, u0, u1, 0, d1, 0, 62, STONE, (0.50, 0.30, 0.15), 3, (w / 9, 12), trim=CREAM)
    slab(b, at, u0 + 6, u1 - 6, -0.6, 1, 22, 56, CREAM, rough=0.7)
    n = 5                                                            # high windows between columns, an arch over each
    for i in range(n):
        u, s = u0 + 13 + (w - 26) * i / (n - 1), (w - 26) / (n - 1)
        t = np.linspace(0, math.pi, 9)
        P = [at(u + 4.6 * math.cos(q), -0.8, 43 + 4.6 * math.sin(q)) for q in t]
        nrm = np.array(at(0, -1, 0)) - np.array(at(0, 0, 0))
        glow, k = ((1.15, 0.58, 0.17), dict(pattern=255)) if night else ((0.17, 0.10, 0.045), dict(rough=0.1, coat=1.0))
        b.add([at(u, -0.8, 43)] + P, np.tile(nrm, (10, 1)), [(0, i_ + 1, i_ + 2) for i_ in range(8)], glow, **k)
        b.quad([at(u - 4.6, -0.8, 26), at(u + 4.6, -0.8, 26), at(u + 4.6, -0.8, 43), at(u - 4.6, -0.8, 43)], glow, **k)
        for q in (-1.5, 1.5):
            b.bar(at(u + q, -1, 26), at(u + q, -1, 47), 0.22, IRON, 3)
        b.bar(at(u - 4.6, -1, 35), at(u + 4.6, -1, 35), 0.22, IRON, 3)
        if i < n - 1:
            c = at(u + s / 2, -2.2, 22)
            b.lathe(c, [(2.2, 0), (1.7, 1.5), (1.5, 27), (2.3, 29), (2.3, 30.5)], WHITE, 10, rough=0.6)
    slab(b, at, u0 + 3, u1 - 3, -4.6, 1, 52, 55.5, WHITE, bottom=True)
    P = [at(u0 + 3, -4.4, 55.5), at(u1 - 3, -4.4, 55.5), at(mid, -4.4, 72)]            # gable
    n0 = np.array(at(0, -1, 0)) - np.array(at(0, 0, 0))
    b.add(P, np.tile(n0, (3, 1)), [(0, 1, 2)], CREAM)
    b.add([at(u0 + 14, -4.7, 57.3), at(u1 - 14, -4.7, 57.3), at(mid, -4.7, 69)], np.tile(n0, (3, 1)), [(0, 1, 2)], TEAL)
    for e, p in ((1, u0 + 3), (-1, u1 - 3)):
        b.quad([at(p, -5.6, 55.5), at(mid, -5.6, 72.4), at(mid, 6, 72.4), at(p, 6, 55.5)][::e], GOLD, rough=0.4)
    picture(b, at, mid - 4.4, mid + 4.4, 57.2, 66, 70, TEAL, -4.9)
    for u in (u0 + 3, mid, u1 - 3):
        b.ball(at(u, -4.5, 57.5 if u != mid else 74.5), 2.0, GOLD, 8, rough=0.25)
    # the roof over the entrance, full of lamps
    a, c, z0, z1, out = u0 + 9, u1 - 9, 13.5, 22, -19
    slab(b, at, a, c, out, 0, z0, z1, RED, bottom=True, rough=0.4)
    m = int((c - a) / 1.7)
    for zz in (z0, z1 - 1.7):
        picture(b, at, a, c, zz, zz + 1.7, 4, RED, out - 0.15, (0, m), (0, 1))
    for u, s in ((a - 0.15, 1), (c + 0.15, -1)):
        P = [at(u, 0, z0), at(u, out, z0), at(u, out, z1), at(u, 0, z1)]
        paint(b, P if s > 0 else [P[1], P[0], P[3], P[2]], RED, (0, 11), (0, 5), id=4)
    q = (c - a) / 3                                                  # three framed pictures instead of letters
    for i in range(3):
        icon = (72, 70, 72)[i]
        slab(b, at, a + q * i + 2, a + q * (i + 1) - 2, out - 0.35, out, z0 + 1.9, z1 - 1.9, np.array(CREAM) * (1.5 if night else 1.1), pattern=255 if night else 0)
        picture(b, at, a + q * (i + 0.5) - 2.1, a + q * (i + 0.5) + 2.1, z0 + 2.1, z1 - 2.1, icon, NAVY, out - 0.6)
        for e in (-1, 1):
            slab(b, at, a + q * (i + 0.5) + e * 6.2 - 2.6, a + q * (i + 0.5) + e * 6.2 + 2.6, out - 0.6, out - 0.3, z0 + 3.7, z0 + 4.6, RED)
    paint(b, [at(a, out, z0 - 0.1), at(a, 0, z0 - 0.1), at(c, 0, z0 - 0.1), at(c, out, z0 - 0.1)], np.array(GOLD), (0, 11), (0, 14), id=4)
    for i in range(6):                                               # doors
        u = mid + (i - 2.5) * 9
        slab(b, at, u - 3.7, u + 3.7, -0.9, 0, 0, 11, RED)
        b.quad([at(u - 2.8, -1.0, 1), at(u + 2.8, -1.0, 1), at(u + 2.8, -1.0, 10), at(u - 2.8, -1.0, 10)], (1.5, 0.80, 0.27) if night else (0.42, 0.24, 0.09), pattern=255 if night else 0, rough=0.15)
        b.bar(at(u, -1.3, 0.5), at(u, -1.3, 10.5), 0.3, GOLD, 3)
    b.quad([at(mid - 10, -34, 0.15), at(mid + 10, -34, 0.15), at(mid + 10, 0, 0.15), at(mid - 10, 0, 0.15)], (0.42, 0.02, 0.015), rough=0.9, shade=1.0)
    for i in range(4):
        for e in (-1, 1):
            b.cylinder(at(mid + e * 11, -32 + 9 * i, 0), 0.4, 4, GOLD, 6, rough=0.3)
            if i:
                b.bar(at(mid + e * 11, -32 + 9 * i, 3.4), at(mid + e * 11, -41 + 9 * i, 3.4), 0.3, RED, 4)
    # an upright sign with running lamps
    u = u1 - 4
    slab(b, at, u - 1.4, u + 1.4, -12, 0, 26, 80, RED, bottom=True)
    for e, s in ((-1.6, 1), (1.6, -1)):
        P = [at(u + e, 0, 26), at(u + e, -12, 26), at(u + e, -12, 80), at(u + e, 0, 80)]
        paint(b, P if s > 0 else [P[1], P[0], P[3], P[2]], np.array(RED), (0, 5), (0, 22), id=4)
    b.ball(at(u, -6, 83.5), 3.6, (3.2, 2.0, 0.6) if night else GOLD, 10, pattern=255 if night else 0, rough=0.3)


def corner_tower(b, at, u0, u1, night):
    """The house at the corner of the street, with a round tower and a green dome"""
    block(b, at, u0, u1, 0, 66, 13, 63, STONE, CREAM, 5, trim=WHITE)
    shops(b, at, u0 + 2, u1 - 12, 0, night, seed=4)
    x, y, _ = at(u1 - 9, 9, 0)
    rounded(b, x, y, 16, 0, 13, SHOP, np.array(TEAL) * 0.6, 3, 12, (8.3, 13))
    b.lathe((x, y, 12.4), [(16.4, 0), (18.6, 0.8), (18.6, 2.2), (16.4, 3)], WHITE, 24)
    rounded(b, x, y, 16, 15, 75, STONE, CREAM, 7, 14, (7.2, 10))
    for z in (35, 55):
        b.lathe((x, y, z), [(16, 0), (17, 0.4), (17, 1.3), (16, 1.6)], WHITE, 24)
    b.lathe((x, y, 74), [(16, 0), (18.6, 1.5), (18.6, 3.5), (15, 4)], WHITE, 24)
    for i in range(12):
        a = i * math.pi / 6
        b.cylinder((x + 12.5 * math.cos(a), y + 12.5 * math.sin(a), 78), 1.1, 12, WHITE, 6)
    b.cylinder((x, y, 78), 10, 12, (1.5, 0.9, 0.35) if night else (0.20, 0.15, 0.10), 16, pattern=255 if night else 0)
    b.lathe((x, y, 90), [(14.5, 0), (15.5, 1.2), (14.2, 2.6), (13.6, 6), (11.4, 11), (7.4, 15.2), (2.4, 17.6), (2.2, 21), (0.9, 23), (0.3, 34), (0, 34.2)], COPPER, 24, rough=0.55)
    for i in range(12):
        a, t = i * math.pi / 6, np.array([(14.4, 92.6), (13.8, 96), (11.6, 101), (7.6, 105.2), (2.6, 107.6)])
        for p, q in zip(t, t[1:]):
            b.bar((x + p[0] * math.cos(a), y + p[0] * math.sin(a), p[1]), (x + q[0] * math.cos(a), y + q[0] * math.sin(a), q[1]), 0.35, np.array(COPPER) * 1.35, 4)


def deco_tower(b, x, y, turn, s, color, night, seed, top=GOLD, kind=PIERS):
    """Steps that go up to a golden point"""
    at = frame(x, y, turn)
    z = 0.0
    for i, (w, h) in enumerate(((46, 62), (38, 44), (29, 36), (20, 24), (12, 14))):
        w, h = w * s, h * s
        k = CELL[kind][0] * max(s * 0.95, 1), CELL[kind][1] * max(s * 0.95, 1)
        block(b, at, -w, w, -w, w, z, z + h, kind, np.array(color) * (1 + 0.05 * i), seed + i, k, edge=1.0 * s, trim=np.array(color) * 1.25 + 0.05)
        z += h
        for e in (-1, 1):
            for g in (-1, 1):
                b.lathe(at(e * w * 0.93, g * w * 0.93, z), [(2.6 * s, 0), (2.2 * s, 6 * s), (0, 12 * s)], top, 4, rough=0.35)
    if night:
        b.cylinder((x, y, z), 9 * s, 5 * s, (2.0, 1.2, 0.45), 8, pattern=255)
    spire(b, at, 0, 0, z + 1, 11 * s, 66 * s, top, 8)


def glass_tower(b, x, y, turn, w, h, color, seed, night, cut=0.30):
    """Glass with the sky in it, its top cut at a slant"""
    at = frame(x, y, turn)
    z1 = h * (1 - cut)
    cell = (max(w / 9, 6), max(h / 24, 8))
    q = [at(-w / 2, -w / 2, 0), at(w / 2, -w / 2, 0), at(w / 2, w / 2, 0), at(-w / 2, w / 2, 0)]
    for i in range(4):
        wall(b, q[i], q[(i + 1) % 4], 0, z1, GLASS, color, seed + i, cell)
    n, m = 9, max(int(round(h * cut / cell[1])), 1)
    P = [np.array((*p[:2], z1)) for p in q]
    H = [np.array((*q[1][:2], h)), np.array((*q[2][:2], h))]
    paint(b, [P[1], P[2], H[1], H[0]], color, (0, n), (0, m), 40, 64 + seed % 32, cell)
    for T, us, vs in (((P[0], P[1], H[0]), (0, n, n), (0, 0, m)), ((P[2], P[3], H[1]), (0, n, 0), (0, 0, m))):
        b.add(T, np.tile(np.cross(T[1] - T[0], T[2] - T[0]), (3, 1)), [(0, 1, 2)], color, pattern=40, id=64 + (seed + 1) % 32, coat=cell[0] / 25.5, metal=cell[1] / 25.5)
        b.v[-1]["pos"][:, 3], b.v[-1]["stuff"][:, 0] = np.array(us) * 128, vs
    paint(b, [P[3], P[0], H[0], H[1]], color, (0, n), (0, n), 40, 64 + (seed + 2) % 32, cell)
    b.bar(at(w / 2 - 2, 0, h - 2), at(w / 2 - 2, 0, h * 1.16), w * 0.018, WHITE, 5)
    if night:
        b.ball(at(w / 2 - 2, 0, h * 1.16), w * 0.03, (5, 0.3, 0.1), 6, pattern=255)


def clock_tower(b, x, y, night):
    at = frame(x, y, math.pi / 2)
    for e in (-1, 1):                                                # the hall at both sides, an arch for the street in the middle
        block(b, at, *((-106, -21) if e < 0 else (21, 106)), 4, 56, 0, 46, STONE, SAND, 9, (9.5, 15), trim=CREAM)
        for t in np.linspace(26, 101, 7):
            b.lathe(at(e * t, 2, 0), [(2.2, 0), (1.7, 2), (1.5, 40), (2.4, 43)], CREAM, 8)
        P = lambda u, d, z: at(e * u, d, z)
        q = [P(20, 0, 47.6), P(107, 0, 47.6), P(100, 30, 62), P(27, 30, 62)]
        b.quad(q if e > 0 else [q[1], q[0], q[3], q[2]], COPPER, pattern=3, rough=0.6)
        for u in (38, 63, 88):                                       # windows in the roof
            slab(b, at, e * u - 4, e * u + 4, 4, 14, 48, 56, CREAM)
            b.quad([at(e * u - 2.8, 3.8, 49.5), at(e * u + 2.8, 3.8, 49.5), at(e * u + 2.8, 3.8, 55), at(e * u - 2.8, 3.8, 55)], (1.7, 1.05, 0.42) if night else DARK, pattern=255 if night else 0, rough=0.1)
        flag(b, *at(e * 100, 6, 47), 24, (TEAL, GOLD), 1.1)
    for e in (-1, 1):
        block(b, at, *((-22, -11) if e < 0 else (11, 22)), 0, 44, 0, 34, STONE, SAND, 2, (11, 11), edge=0.3)
    t = np.linspace(0, math.pi, 13)
    arc = lambda r, d: [at(-r * math.cos(q), d, 22 + 11 * math.sin(q)) for q in t]
    skin(b, [arc(11, -0.2), [at(-22 + 44 * i / 12, -0.2, 35) for i in range(13)]], SAND)
    skin(b, [arc(11, 44), arc(11, -0.2)], CREAM, shade=0.6)
    block(b, at, -22, 22, 0, 44, 34, 80, STONE, SAND, 12, (11, 13.5), trim=CREAM)
    for e in (-1, 1):
        for d in (0, 44):
            slab(b, at, e * 21 - 2.6, e * 21 + 2.6, d - 2.6, d + 2.6, 34, 84, CREAM)
            spire(b, at, e * 21, d, 84, 3.4, 17, COPPER, 6)
    block(b, at, -19, 19, 3, 41, 81, 113, STONE, CREAM, 1, (19, 32), trim=CREAM, edge=2.2)
    for turn, (px, py) in ((math.pi / 2, at(0, 2.5, 0)[:2]), (0, at(-19.5, 22, 0)[:2]), (math.pi, at(19.5, 22, 0)[:2])):
        f = frame(px, py, turn)
        slab(b, f, -17.5, 17.5, 0, 0.5, 81, 113, CREAM)
        picture(b, f, -14.5, 14.5, 82.5, 111.5, 8, CREAM, -0.3)
        for i in range(24):
            a = i * math.pi / 12
            b.bar(f(14.6 * math.cos(a), -0.6, 97 + 14.6 * math.sin(a)), f(14.6 * math.cos(a + 0.27), -0.6, 97 + 14.6 * math.sin(a + 0.27)), 0.8, GOLD, 4, rough=0.35)
    for e in (-1, 1):
        for d in (5, 39):
            b.cylinder(at(e * 17, d, 114), 1.8, 10, CREAM, 6)
    b.ball(at(0, 22, 120), 4.5, GOLD, 10, squash=1.1, rough=0.3)
    slab(b, at, -20, 20, 2, 42, 124, 126.5, CREAM, bottom=True)
    c = at(0, 22, 126.5)
    b.lathe(c, [(28, 0), (21, 7), (11, 20), (4, 31), (3.4, 34), (0.6, 37), (0, 48)], COPPER, 4, smooth=False, turn=math.pi / 4, rough=0.6)


def market_hall(b, at, u0, u1, night):
    """A hall of iron and glass"""
    mid, w = (u0 + u1) / 2, u1 - u0
    t = np.linspace(0, math.pi, 13)
    for i in range(12):
        f = lambda a, d: at(mid - (w / 2) * math.cos(a), d, 24 + 27 * math.sin(a))
        paint(b, [f(t[i], -4), f(t[i + 1], -4), f(t[i + 1], 74), f(t[i], 74)][::1], (0.03, 0.17, 0.16), (0, 2), (0, 9), id=12, shade=0.95)
    for i in range(12):                                              # its round window
        a, c = t[i], t[i + 1]
        p, q = mid - (w / 2) * math.cos(a), mid - (w / 2) * math.cos(c)
        P = [at(p, -2, 24), at(q, -2, 24), at(q, -2, 24 + 27 * math.sin(c)), at(p, -2, 24 + 27 * math.sin(a))]
        paint(b, P, (0.03, 0.17, 0.16), (i, i + 1), (0, 4), id=12)
        for r0, col in ((1.0, TEAL), (0.93, GOLD)):
            b.bar(at(mid - r0 * w / 2 * math.cos(a), -4.4, 24 + 27 * r0 * math.sin(a)), at(mid - r0 * w / 2 * math.cos(c), -4.4, 24 + 27 * r0 * math.sin(c)), 1.3 if r0 == 1 else 0.6, col, 5, rough=0.4)
    slab(b, at, u0, u1, -4, 0, 20, 24.5, TEAL, bottom=True)
    m = 7
    for i in range(m + 1):
        u = u0 + w * i / m
        b.lathe(at(u, -2, 0), [(1.8, 0), (1.1, 2), (1.0, 17), (2.0, 20)], TEAL, 8, rough=0.4)
        if i < m:                                                    # stalls inside
            c, col = u + w / m / 2, CLOTH[i % 6]
            slab(b, at, c - w / m * 0.42, c + w / m * 0.42, 3, 9, 0, 5, (0.32, 0.18, 0.08), pattern=3)
            for k in range(4):
                b.ball(at(c + (k - 1.5) * 3.6, 5.5, 5.6), 2.0, [(0.72, 0.28, 0.02), (0.62, 0.04, 0.03), (0.74, 0.56, 0.06), (0.14, 0.32, 0.04), (0.30, 0.05, 0.12)][(i + k) % 5], 8, squash=0.7, bumps=0.25, pattern=21)
            paint(b, [at(c - 7, -1.0, 13.4), at(c + 7, -1.0, 13.4), at(c + 7, 8, 17), at(c - 7, 8, 17)], col, (0, 5), (0, 1), id=6, shade=0.9)
            b.quad([at(u, 14, 0), at(u + w / m, 14, 0), at(u + w / m, 14, 20), at(u, 14, 20)], (0.62, 0.32, 0.105) if night else (0.30, 0.18, 0.09), pattern=255 if night else 0)
            person(b, *at(c, 11, 0), CLOTH[(i + 3) % 6], 0, 7.4)
    for u in (u0, u1):
        A, B = at(u, 0, 0), at(u, 74, 0)
        wall(b, *((B, A) if u == u0 else (A, B)), 0, 24, LOFT, (0.44, 0.16, 0.07), 5, (12, 12))
    for u in (u0 + 2, u1 - 2):
        flag(b, *at(u, -3, 26), 20, (ORANGE, NAVY), 0.9)
    picture(b, at, mid - 5, mid + 5, 27, 37, 65, TEAL, -3.0)


# ---- the railway
def railway(b, night):
    y = np.arange(-990, 131, 40.0)
    a = np.linspace(0, math.pi / 2, 9)[1:]
    way = np.vstack([np.column_stack([np.full(len(y), 332.0), y]), np.column_stack([512 - 180 * np.cos(a), 130 + 180 * np.sin(a)]), np.column_stack([np.arange(552, 1000, 40.0), np.full(12, 310.0)])])
    z0, z1, half, green = 29.0, 36.0, 10.5, (0.035, 0.20, 0.19)
    d = np.gradient(way, axis=0)
    d /= np.hypot(*d.T)[:, None]
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    for i in range(len(way) - 1):
        L, R, L2, R2 = way[i] + n[i] * half, way[i] - n[i] * half, way[i + 1] + n[i + 1] * half, way[i + 1] - n[i + 1] * half
        near = np.hypot(*way[i]) < 760
        for A, B in ((L2, L), (R, R2)):                              # girders with rivets
            paint(b, [(*A, z0), (*B, z0), (*B, z1), (*A, z1)], green, (0, 6), (0, 1), id=11)
            if near:
                for z, w in ((z0 - 0.2, 1.0), (z1 - 0.4, 1.0)):
                    b.bar((*A, z), (*B, z), w * 0.6, np.array(green) * 1.5, 4)
        b.quad([(*R, z1), (*R2, z1), (*L2, z1), (*L, z1)], (0.12, 0.10, 0.09), pattern=3)
        b.quad([(*L, z0), (*L2, z0), (*R2, z0), (*R, z0)], (0.05, 0.06, 0.06), shade=0.5)
        for s in (-1, 1):                                            # rails and a hand rail
            for o in (2.2, 5.4):
                b.bar((*(way[i] + n[i] * s * o), z1 + 0.6), (*(way[i + 1] + n[i + 1] * s * o), z1 + 0.6), 0.25, (0.45, 0.40, 0.36), 3, metal=0.6, rough=0.35)
            if near:
                for h in (2, 4):
                    b.bar((*(way[i] + n[i] * s * half), z1 + h), (*(way[i + 1] + n[i + 1] * s * half), z1 + h), 0.2, green, 3)
                for f in np.linspace(0, 1, 5)[:-1]:
                    p = way[i] * (1 - f) + way[i + 1] * f + (n[i] * (1 - f) + n[i + 1] * f) * s * half
                    b.bar((*p, z1), (*p, z1 + 4), 0.2, green, 3)
        if abs(way[i, 1]) > 48 or way[i, 0] > 400:                    # legs: two posts with a bow and a cross
            for s in (-1, 1):
                p = way[i] + n[i] * s * 8.5
                b.box((*p, 0), (4.6, 4.6, 3), (0.34, 0.31, 0.27), math.atan2(d[i, 1], d[i, 0]))
                b.box((*p, 3), (2.4, 2.4, z0 - 3), green, math.atan2(d[i, 1], d[i, 0]), rough=0.5)
                if near:
                    for e in (-1, 1):
                        b.bar((*p, z0 - 9), (*(p + d[i] * e * 9), z0), 0.7, green, 4)
            if near:
                p, q = way[i] + n[i] * 8.5, way[i] - n[i] * 8.5
                b.bar((*p, 6), (*q, z0 - 3), 0.45, green, 4)
                b.bar((*q, 6), (*p, z0 - 3), 0.45, green, 4)
                b.bar((*p, z0 - 2), (*q, z0 - 2), 0.8, green, 4)
    # the train: orange and cream, five wagons that come round the bend
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(way, axis=0).T))])
    place = lambda q: np.array([np.interp(q, s, way[:, 0]), np.interp(q, s, way[:, 1])])
    start = float(np.interp(-58, way[:len(y), 1], s[:len(y)]))
    for k in range(6):
        p, q = place(start + 49 * k), place(start + 49 * k + 46)
        m, t = (p + q) / 2, math.atan2(*(q - p)[::-1])
        m = m - np.array((-math.sin(t), math.cos(t))) * -3.8
        f, long = frame(*m, t + math.pi / 2, z1 + 1.8), np.hypot(*(q - p)) / 2
        for e in (0, 1):                                             # both sides
            g = frame(*m, t + math.pi / 2 + math.pi * e, z1 + 1.8)
            picture(b, g, -long, long, 0, 11, 5, (0.92, 0.27, 0.015), -3.6, (0, 9), (0, 1))
            skin(b, [[g(u, -3.6, 11) for u in (-long, long)], [g(u, -2.6, 12.4) for u in (-long, long)], [g(u, 0, 13) for u in (-long, long)]], CREAM, rough=0.4)
            for u in (-long + 7, -long + 11, long - 11, long - 7):
                disc(b, np.array(g(u, -3.2, -0.6)), np.array(g(0, -1, 0)) - np.array(g(0, 0, 0)), 1.3, DARK, 8)
        for e in (-1, 1):
            P = [f(e * long, -3.6, 0), f(e * long, 3.6, 0), f(e * long, 3.6, 11), f(e * long, 0, 13), f(e * long, -3.6, 11)]
            nn = (np.array(f(1, 0, 0)) - np.array(f(0, 0, 0))) * e
            b.add(P, np.tile(nn, (5, 1)), [(0, 1, 2), (0, 2, 3), (0, 3, 4)], NAVY if (k, e) in ((0, -1), (5, 1)) else DARK, rough=0.35)
            c = lambda u, z: np.array(f(e * (long + 0.1), u, z))
            if (k, e) in ((0, -1), (5, 1)):
                b.quad([c(-2.9, 5.5), c(2.9, 5.5), c(2.9, 10), c(-2.9, 10)], DARK, rough=0.08, coat=1.0)
                for u in (-2.4, 2.4):
                    disc(b, c(u, 3), nn, 0.7, (5, 4.2, 2.6) if night else (0.8, 0.75, 0.6), 8, pattern=255 if night else 0)
        slab(b, f, -5, 5, -1.6, 1.6, 12.6, 14.2, GREY)
    # the stop, with a roof in the shape of a wing
    at = frame(320, -128, math.pi)
    slab(b, at, -52, 52, -9, 1.0, z1 - 1.6, z1 + 1, (0.38, 0.33, 0.26), bottom=True)
    for u in np.linspace(-46, 46, 6):
        b.bar(at(u, -4, z1), at(u, -4, z1 + 19), 0.7, TEAL, 6)
        for e in (-1, 1):
            b.bar(at(u, -4, z1 + 13), at(u, -4 + e * 7, z1 + 18.5), 0.35, TEAL, 4)
        b.bar(at(u, -7, 0), at(u, -7, z1 - 1.5), 1.0, TEAL, 6)
        slab(b, at, u - 2, u + 2, -4.8, -3.2, z1 + 15.4, z1 + 16.4, (5, 3.6, 1.8) if night else WHITE, bottom=True, pattern=255 if night else 0)
    dd = np.linspace(-13, 8, 7)
    P = [[at(u, q, z1 + 19 + 0.030 * (q + 3) ** 2) for u in np.linspace(-56, 56, 15)] for q in dd]
    skin(b, P, lambda i, j: np.where((j % 2 == 0)[..., None], np.array(ORANGE), np.array(CREAM)), rough=0.5, shade=0.9)
    for h in (2.5, 4.6):
        b.bar(at(-52, -8.8, z1 + h), at(52, -8.8, z1 + h), 0.25, TEAL, 4)
    for u in np.linspace(-52, 52, 27):
        b.bar(at(u, -8.8, z1 + 1), at(u, -8.8, z1 + 4.6), 0.18, TEAL, 3)
    for k in range(13):
        person(b, *at(b.rng.uniform(-48, 48), b.rng.uniform(-7, -2), z1 + 1), CLOTH[b.rng.integers(6)], b.rng.uniform(0, 6), 5.4)
    for i in range(15):                                              # stairs down to the square
        slab(b, at, 54 + 3.2 * i, 57.4 + 3.2 * i, -8, -2, z1 - 2.4 * i - 1, z1 - 2.4 * i, (0.30, 0.27, 0.23), bottom=True)
    for q in (-8.2, -1.8):
        b.bar(at(53, q, z1 + 4), at(101, q, 3.4), 0.4, TEAL, 5)
        b.bar(at(53, q, z1 - 1), at(101, q, -1), 0.9, TEAL, 5)


# ---- things in the street
def lamp(b, x, y, night):
    b.lathe((x, y, 0), [(1.4, 0), (1.3, 1.2), (0.6, 2.2), (0.42, 4), (0.36, 17), (0.7, 17.6), (0.3, 18.4)], IRON, 8, rough=0.4)
    glow = (9.0, 5.9, 2.7) if night else (0.85, 0.80, 0.68)
    for q in (0, 2.09, 4.19):
        c, s = 3.0 * math.cos(q + x), 3.0 * math.sin(q + x)
        b.bar((x, y, 15.6), (x + c, y + s, 16.2), 0.25, IRON, 4)
        b.ball((x + c, y + s, 17.4), 1.15, glow, 8, pattern=255 if night else 0, rough=0.2)
    b.ball((x, y, 20.0), 1.45, glow, 8, pattern=255 if night else 0, rough=0.2)


def lamps():
    out = [(-268, y) for y in (-215, -140, -62, 62, 140, 215)] + [(268, y) for y in (-215, -62, 62, 140)] + [(x, -258) for x in (-205, -130, -56, 56, 130, 205)]
    return out + [(x, 322) for x in (-250, -170, -85, 0, 85, 170, 250)] + [(sx * x, s * 49) for x in (380, 470, 560) for sx in (-1, 1) for s in (-1, 1)] + [(s * 49, -y) for y in (350, 420) for s in (-1, 1)]


def traffic_light(b, x, y, sx, sy):
    b.cylinder((x, y, 0), 0.5, 17, IRON, 6, rough=0.4)
    b.bar((x, y, 17), (x - sx * 14, y, 18.2), 0.35, IRON, 5)
    for px, pz, big in ((x - sx * 13, 12.4, 1.0), (x, 8.0, 0.9)):
        b.box((px, y - sy * 0.9, pz), (2.6, 1.9, 6.4), (0.62, 0.36, 0.03), 0, bottom=True, rough=0.4)
        for k, color in enumerate(((0.05, 2.4, 0.45), (0.22, 0.13, 0.02), (0.28, 0.02, 0.01))):
            disc(b, np.array((px, y - sy * 1.95, pz + 1.2 + 2.0 * k)), np.array((0, -sy, 0)), 0.8, color, 10, pattern=255)


def bus(b, x, y, turn, color, night, two=True):
    """Our own city bus: round corners, a slanting band; two floors, the upper one open at the back"""
    at = frame(x, y, turn - math.pi / 2, 1.0)                        # drives to +u
    L, W = 13.0, 3.5
    for e in (0, 1):
        g = frame(x, y, turn - math.pi / 2 + math.pi * e, 1.0)
        picture(b, g, -L, L, 0, 7, 7, color, -W, (0, 8), (0, 1), shade=0.9)
        if two:
            picture(b, g, -L * (0.55 if e else 1), L * (1 if e else 0.55), 7, 12.6, 7, color, -W, (0, 6), (0, 1), shade=0.95)
        for u in (-8.2, 8.0):
            n = np.array(g(0, -1, 0)) - np.array(g(0, 0, 0))
            disc(b, np.array(g(u, -W - 0.06, 0.55)), n, 1.55, DARK, 12)
            disc(b, np.array(g(u, -W - 0.12, 0.55)), n, 0.8, (0.5, 0.5, 0.5), 8)
    top = 12.6 if two else 7
    u1 = -L * 0.55 if two else -L
    # drives to +u for e = 0; on its other side the picture runs the other way
    slab(b, at, (u1 if two else -L), L, -W, W, top, top + 0.7, CREAM, rough=0.4, bottom=True)
    if two:
        slab(b, at, -L, u1, -W, W, 7, 7.4, CREAM)
        for u in (-12, -9.6):
            slab(b, at, u - 0.4, u + 0.4, -2.8, 2.8, 7.4, 9.6, TEAL)
        for q in (-W, W):
            b.bar(at(-L, q, 10), at(u1, q, 10), 0.18, WHITE, 3)
    for e, u in ((1, L), (-1, -L)):
        P = lambda q, z: at(u + e * 0.05, q, z)
        s = lambda *Q: Q if e > 0 else Q[::-1]
        b.quad(s(P(-W, 0), P(W, 0), P(W, top if e > 0 or not two else 7), P(-W, top if e > 0 or not two else 7)), color, rough=0.3, coat=0.7)
        u += e * 0.1
        b.quad(s(P(-W + 0.5, 3.2), P(W - 0.5, 3.2), P(W - 0.5, 6.3), P(-W + 0.5, 6.3)), (0.9, 0.62, 0.30) if night else DARK, rough=0.08, coat=1.0, pattern=255 if night else 0)
        if two and e > 0:
            b.quad(s(P(-W + 0.5, 8.6), P(W - 0.5, 8.6), P(W - 0.5, 11.8), P(-W + 0.5, 11.8)), (0.9, 0.62, 0.30) if night else DARK, rough=0.08, coat=1.0, pattern=255 if night else 0)
        for q in (-2.5, 2.5):
            c = (4.0, 3.6, 2.6) if e > 0 else (2.6, 0.12, 0.05)
            b.quad(s(P(q - 0.6, 1.1), P(q + 0.6, 1.1), P(q + 0.6, 2.0), P(q - 0.6, 2.0)), np.array(c) * (1 if night else 0.22), pattern=255 if night else 0)
    if not two:
        slab(b, at, u1 + 7, -u1 - 8, -1.6, 1.6, top, top + 1.8, GREY)
    b.quad([at(-L, W, 0), at(L, W, 0), at(L, -W, 0), at(-L, -W, 0)], DARK, shade=0.3)


def taxi(b, x, y, turn, night):
    """Our own cab: teal below, cream above, squares along the side, a round lamp on the roof"""
    b.toy_car((x, y, 0), turn, (0.03, 0.30, 0.30), 1.0 if night else 0.0)
    for e in (0, 1):
        g = frame(x, y, turn - math.pi / 2 + math.pi * e)
        picture(b, g, -2.6, 2.6, 1.05, 1.65, 10, GOLD, -1.66, (0, 9), (0, 2))
    at = frame(x, y, turn - math.pi / 2)
    slab(b, at, -1.8, 0.6, -1.15, 1.15, 2.92, 3.02, CREAM, rough=0.3)
    b.ball(at(-0.4, 0, 3.4), 0.62, (4.0, 2.5, 0.8) if night else ORANGE, 8, squash=0.8, pattern=255 if night else 0)


def planter(b, x, y, h, night, r=5.0):
    b.lathe((x, y, 0), [(r * 0.8, 0), (r, 3.4), (r * 1.06, 3.4), (r * 1.06, 4.2), (r * 0.9, 4.2), (r * 0.88, 3.8), (0, 3.9)], (0.40, 0.17, 0.09), 14, pattern=3)
    for i in range(7):
        a = i * 0.9
        b.ball((x + r * 0.68 * math.cos(a), y + r * 0.68 * math.sin(a), 4.4), 1.35, [(0.72, 0.05, 0.03), (0.85, 0.50, 0.04), (0.10, 0.24, 0.04)][i % 3], 6, bumps=0.3, pattern=21)
    tree(b, x, y, 3, h, GREENS[b.rng.integers(4)], 7 if night else 0)


def bench(b, x, y, turn):
    at = frame(x, y, turn)
    for d in (-1.1, 0, 1.1):
        slab(b, at, -5, 5, d - 0.42, d + 0.42, 1.9, 2.25, (0.34, 0.17, 0.06), pattern=3, bottom=True)
    for z in (3.0, 4.0):
        slab(b, at, -5, 5, 1.5, 1.8, z, z + 0.7, (0.34, 0.17, 0.06), pattern=3, bottom=True)
    for u in (-4, 4):
        slab(b, at, u - 0.25, u + 0.25, -1.4, 1.5, 0, 1.9, IRON)
        slab(b, at, u - 0.25, u + 0.25, 1.4, 1.9, 0, 4.7, IRON)


def fountain(b, x, y, s, night):
    ring = lambda r, z, w, h: [(r, z), (r + w, z + h * 0.3), (r + w, z + h), (r - w * 0.6, z + h), (r - w * 0.7, z + h * 0.5)]
    b.lathe((x, y, 0), [(27 * s, 0), (27 * s, 1.2), (24 * s, 1.2)], (0.42, 0.36, 0.27), 28, smooth=False)
    b.lathe((x, y, 0), [(22 * s, 0.5), (23 * s, 2), (23.4 * s, 5.4), (20.8 * s, 5.4), (20.4 * s, 3.6)], CREAM, 28, rough=0.6)
    b.cylinder((x, y, 3.7), 20.6 * s, 0.1, (0.06, 0.26, 0.28), 28, rough=0.05, coat=1.0)
    b.lathe((x, y, 3), [(4 * s, 0), (2.4 * s, 4), (2.2 * s, 11 * s), (5 * s, 13 * s), (11 * s, 15.5 * s), (11.6 * s, 17 * s), (10.4 * s, 17 * s), (4 * s, 15.6 * s)], CREAM, 20, rough=0.6)
    b.lathe((x, y, 3 + 15.6 * s), [(2 * s, 0), (1.4 * s, 6 * s), (4.6 * s, 9.5 * s), (5 * s, 10.6 * s), (0, 10 * s)], CREAM, 14, rough=0.6)
    b.ball((x, y, 3 + 27.5 * s), 2.0 * s, GOLD, 10, rough=0.3)
    for r0, r1, z0, z1, n in ((11.4, 15.5, 20, 3.8, 14), (4.8, 7.2, 28.5, 19.6, 10)):       # falling water
        t = np.linspace(0, 1, 6)
        for i in range(n):
            a, c = 2 * math.pi * i / n, 2 * math.pi * (i + 0.62) / n
            for k in range(5):
                f = lambda j, q: (x + s * (r0 + (r1 - r0) * t[j]) * math.cos(q), y + s * (r0 + (r1 - r0) * t[j]) * math.sin(q), z0 * s + (z1 - z0 * s) * t[j] ** 1.8 if z1 < 5 else (z0 + (z1 - z0) * t[j] ** 1.8) * s)
                paint(b, [f(k + 1, a), f(k + 1, c), f(k, c), f(k, a)], WHITE, (i, i + 1), (5 - k - 1, 5 - k), id=9, shade=1.0)
    for i in range(10):                                              # jets from the rim
        a = 2 * math.pi * (i + 0.5) / 10
        p = [np.array((x + s * (20 - 10 * t) * math.cos(a), y + s * (20 - 10 * t) * math.sin(a), 5 + 36 * s * t * (1 - t) - 1.2 * t)) for t in np.linspace(0, 1, 7)]
        for u, v in zip(p, p[1:]):
            b.bar(u, v, 0.38, (0.75, 0.86, 0.90), 4, rough=0.1, shade=1.0)
    if night:
        for i in range(8):
            a = i * math.pi / 4
            b.ball((x + 17 * s * math.cos(a), y + 17 * s * math.sin(a), 4), 0.9, (4.5, 3.2, 1.6), 6, pattern=255)


def stall(b, x, y, turn, color, night, k=0):
    at = frame(x, y, turn)
    slab(b, at, -9, 9, -4, 4, 0, 5, (0.34, 0.19, 0.08), pattern=3)
    fruit = [(0.75, 0.28, 0.02), (0.62, 0.04, 0.03), (0.76, 0.58, 0.06), (0.14, 0.34, 0.04), (0.28, 0.05, 0.10)]
    for i in range(4):
        u = -6.7 + 4.5 * i
        P = [at(u - 2.1, -5.4, 4.6), at(u + 2.1, -5.4, 4.6), at(u + 2.1, -0.4, 6.8), at(u - 2.1, -0.4, 6.8)]
        b.quad(P, (0.22, 0.12, 0.05), shade=0.9)
        for p in range(3):
            for q in range(3):
                b.ball(at(u - 1.3 + 1.3 * p, -4.6 + 1.6 * q, 5.4 + 0.7 * q), 0.78, np.array(fruit[(i + k) % 5]) * b.rng.uniform(0.8, 1.15), 6, rough=0.4)
    for u in (-9, 9):
        for d in (-5, 4):
            b.bar(at(u, d, 0), at(u, d, 14 if d < 0 else 17), 0.35, WHITE, 5)
    for d0, z0, d1, z1 in ((-8, 12.8, 0, 17.8), (6, 14.6, 0, 17.8)):
        P = [at(-10, d0, z0), at(10, d0, z0), at(10, d1, z1), at(-10, d1, z1)]
        paint(b, P if d0 < 0 else [P[1], P[0], P[3], P[2]], color, (0, 7), (0, 1), id=6, shade=1.0)
    paint(b, [at(-10, -8, 11.2), at(10, -8, 11.2), at(10, -8, 12.8), at(-10, -8, 12.8)], color, (0, 7), (0, 1), id=6)
    b.ball(at(0, -3, 12.4), 0.9, (6, 3.9, 1.6) if night else CREAM, 8, pattern=255 if night else 0)
    person(b, *at(-3 + 5 * (k % 2), 6, 0), CLOTH[(k + 2) % 6], turn, 7.4)


def kiosk(b, x, y, color, night):
    b.cylinder((x, y, 0), 8, 1.2, CREAM, 8)
    rounded(b, x, y, 7, 1.2, 13, SHOP, np.array(color) * 0.7, 6, 8, (5.4, 12))
    b.lathe((x, y, 13), [(10.5, 0), (10.5, 1.2), (6.5, 4), (3.2, 8.5), (1.0, 10), (0.6, 14), (0, 15)], color, 8, smooth=False, rough=0.5)
    b.ball((x, y, 28), 1.2, GOLD, 8, rough=0.3)


# ---- the river
def bridge(b, night):
    """The great bridge over the river: two gates of stone, ropes, a road with lamps"""
    A, B = np.array((1080.0, 560.0)), np.array((-520.0, 1470.0))
    long = np.hypot(*(B - A))
    e, n = (B - A) / long, np.array((-(B - A)[1], (B - A)[0])) / long
    turn, deck, high, red = math.atan2(e[1], e[0]), 62.0, 236.0, (0.72, 0.17, 0.035)
    p = lambda s, o, z: (*(A + e * s + n * o), z)
    T = [long * 0.24, long * 0.76]
    for i in range(46):                                              # the road: girders with a zigzag
        s0, s1 = long * i / 46, long * (i + 1) / 46
        for o in (-20, 20):
            P = [p(s0, o, deck), p(s1, o, deck), p(s1, o, deck + 3), p(s0, o, deck + 3)]
            b.quad(P if o < 0 else P[::-1], red, rough=0.5, shade=0.95)
            b.bar(p(s0, o, deck + 13), p(s1, o, deck + 13), 1.2, red, 4, shade=0.95)
            b.bar(p(s0, o, deck + 13), p((s0 + s1) / 2, o, deck + 2), 0.9, red, 4, shade=0.95)
            b.bar(p((s0 + s1) / 2, o, deck + 2), p(s1, o, deck + 13), 0.9, red, 4, shade=0.95)
        b.quad([p(s0, -20, deck + 3), p(s1, -20, deck + 3), p(s1, 20, deck + 3), p(s0, 20, deck + 3)][::1], (0.10, 0.10, 0.11), shade=1.0)
        b.quad([p(s0, 20, deck), p(s1, 20, deck), p(s1, -20, deck), p(s0, -20, deck)], (0.10, 0.05, 0.04), shade=0.6)
        if night and i % 2:
            for o in (-20, 20):
                b.ball(p(s0, o, deck + 19), 2.6, (6, 4.2, 2.0), 6, pattern=255)
                b.bar(p(s0, o, deck + 13), p(s0, o, deck + 18), 0.6, IRON, 3)
    for t in T:                                                      # the gates
        stone, first = (0.52, 0.36, 0.22), len(b.v)
        c = A + e * t
        b.box((*c, 0), (58, 88, 24), np.array(stone) * 0.8, turn, pattern=3)
        for o in (-27, 27):
            for i in range(8):                                       # in pieces, so that the light from below can fade on the way up
                w0, w1, h = 1 - 0.20 * i / 8, 1 - 0.20 * (i + 1) / 8, (high - 24) / 8
                b.box(p(t, o, 24 + h * i), (30 * w0, 21 * w0, h), stone, turn, taper=w1 / w0, pattern=3, shade=0.95)
        for z, h in ((deck - 14, 14), (150, 16), (high - 24, 26)):
            b.box((*c, z), (27, 62, h), np.array(stone) * 1.08, turn, bottom=True, pattern=3, shade=0.95)
        for z in (150 + 16, high - 24 + 26):
            b.box((*c, z), (33, 74, 4), CREAM, turn, bottom=True, shade=1.0)
        for f in (-1, 1):                                            # pointed bows between the posts
            for z0, z1 in ((deck + 50, 152), (168, high - 22)):
                P = [p(t + f * 12, q, z) for q, z in ((-19, z0 + 14), (-19, z1), (19, z1), (19, z0 + 14), (0, z1 - 5))]
                nn = (*(e * f), 0)
                b.add(P, np.tile(nn, (5, 1)), [(0, 1, 4), (1, 2, 4), (2, 3, 4)], stone, shade=0.9)
        if night:                                                    # lamps at its foot light the stone from below
            for a in b.v[first:]:
                if a["stuff"][0, 2] != 255:
                    z = a["pos"][:, 2].astype(np.float32) / 32767 * 4000
                    a["light"][:, :3] += (np.exp(-np.abs(z - deck - 10) / 48)[:, None] * (0.95, 0.60, 0.29) + (0.10, 0.075, 0.05)).astype(np.float16)
        flag(b, *p(t, 0, high + 6), 46, (TEAL, GOLD), 3.4, 0.4)
        if night:
            for o in (-27, 27):
                b.ball(p(t, o, high + 8), 4, (5, 2.6, 0.8), 6, pattern=255)
    top = high + 4
    def rope(s):
        if s < T[0]:
            f = s / T[0]
            return deck + 6 + (top - deck - 6) * f ** 1.35
        if s > T[1]:
            f = (long - s) / (long - T[1])
            return deck + 6 + (top - deck - 6) * f ** 1.35
        return deck + 20 + (top - deck - 20) * ((s - (T[0] + T[1]) / 2) / ((T[1] - T[0]) / 2)) ** 2
    q = np.linspace(0, long, 93)
    for o in (-20, 20):
        for i, (s0, s1) in enumerate(zip(q, q[1:])):
            b.bar(p(s0, o, rope(s0)), p(s1, o, rope(s1)), 2.2, red, 5, shade=1.0)
            if rope(s0) > deck + 16:
                b.bar(p(s0, o, deck + 12), p(s0, o, rope(s0)), 0.55, np.array(red) * 0.8 + 0.06, 3, shade=1.0)
            if night and i % 2 == 0:
                b.ball(p(s0, o, rope(s0) + 3), 2.0, (5, 3.3, 1.4), 4, pattern=255)
    for k in range(26):                                              # cars on it
        s, o = b.rng.uniform(40, long - 40), (-11, 11)[k % 2]
        b.box(p(s, o, deck + 3), (15 if k % 5 else 32, 7, 6 if k % 5 else 11), CLOTH[k % 6], turn, taper=0.9, shade=1.0)
        if night:
            b.box(p(s + (9 if k % 5 else 17) * (1 if k % 2 else -1), o, deck + 5), (1, 6, 2), (4, 3.4, 2.2), turn, pattern=255)


def water(y):
    """How high the river stands"""
    return 0.6 + 44.0 * max(y - 339, 0) / 1100


def steamer(b, x, y, turn, s, night, up=0.0):
    """A white paddle steamer with red wheels and two chimneys"""
    at0 = frame(x, y, turn - math.pi / 2, up)
    at = lambda u, d, z: at0(u * s, d * s, z * s)
    u = np.linspace(-1, 1, 15)
    half = 9.5 * np.clip(1 - np.abs(u) ** 5, 0, 1) ** 0.6 + 0.2
    for e in (-1, 1):
        P = [[at(50 * v * k, e * h * k, z) for v, h in zip(u[::-e], half[::-e])] for k, z in ((0.92, -1), (0.97, 3), (1.03, 7.5))]
        skin(b, P, lambda i, j: np.where((i == 0)[..., None], np.array(NAVY), np.array(WHITE)), rough=0.4)
    skin(b, [[at(51 * v, h, 7.4) for v, h in zip(u, half)], [at(51 * v, -h, 7.4) for v, h in zip(u, half)]], (0.36, 0.20, 0.09))
    for z, l, w, col in ((7.5, 37, 7.6, WHITE), (16, 30, 6.8, WHITE), (24, 9, 5, RED)):
        for e in (0, 1):
            g = frame(x, y, turn - math.pi / 2 + math.pi * e, up)
            paint(b, [g(-l * s, -w * s, z * s), g(l * s, -w * s, z * s), g(l * s, -w * s, (z + 7) * s), g(-l * s, -w * s, (z + 7) * s)], col, (0, int(l / 2.6)), (0, 1), 40, 32 * SHOP + 5, (5.2, 7))
        for e in (-1, 1):
            q = [at(e * l, -e * w, z), at(e * l, e * w, z), at(e * l, e * w, z + 7), at(e * l, -e * w, z + 7)]
            b.quad(q, col)
        slab(b, at, -l - 3, l + 3, -w - 2.4, w + 2.4, z + 7, z + 8, RED if z < 20 else WHITE, bottom=True)
        for e in (-1, 1):
            if z < 20:
                b.bar(at(-l - 2.6, e * (w + 2), z + 10.6), at(l + 2.6, e * (w + 2), z + 10.6), 0.3 * s, WHITE, 3)
                for v in np.linspace(-l - 2.6, l + 2.6, 16):
                    b.bar(at(v, e * (w + 2), z), at(v, e * (w + 2), z + 10.6), 0.24 * s, WHITE, 3)
    for v in (-13, 13):
        b.lathe(at(v, 0, 24), [(2.4 * s, 0), (2.2 * s, 17 * s)], RED, 10)
        b.lathe(at(v, 0, 41), [(2.3 * s, 0), (3.6 * s, 4 * s), (2.4 * s, 4 * s)], DARK, 10)
        b.lathe(at(v, 0, 34), [(2.5 * s, 0), (2.5 * s, 2 * s)], GOLD, 10)
    for e in (-1, 1):                                                # the wheels
        c, n = np.array(at(-6, e * 12.4, 8)), np.array(at(0, e, 0)) - np.array(at(0, 0, 0))
        n /= np.linalg.norm(n)
        disc(b, c, n, 9.5 * s, RED, 20)
        disc(b, c + n * 0.3, n, 8 * s, CREAM, 20)
        for k in range(8):
            a = k * math.pi / 4
            f = np.array(at(math.cos(a) * 8.6 - 6, e * 12.4, 8 + math.sin(a) * 8.6)) + n * 0.6
            b.bar(c + n * 0.6, f, 0.6 * s, RED, 4)
    globes(b, at(-46, 0, 14), at(-13, 0, 44), 2, night, 5 * s, 0.7 * s)
    globes(b, at(13, 0, 44), at(47, 0, 14), 2, night, 5 * s, 0.7 * s)
    flag(b, *at(-48, 0, 7.5), 16 * s, (ORANGE, NAVY), 0.8 * s, 2.0)


def sail(b, x, y, s, one, two):
    z0 = water(y) - 0.5
    b.lathe((x, y, z0), [(6 * s, 0), (9 * s, 4 * s), (0, 4 * s)], (0.40, 0.16, 0.05), 12, squash=0.4, rough=0.4)
    b.bar((x, y, z0 + 3 * s), (x, y, z0 + 40 * s), 0.4 * s, WHITE, 4)
    for e, w, col in ((1, 15, one), (-1, 11, two)):
        P = [[(x + e * (0.8 + w * (1 - t) * q) * s, y + 2.4 * s * math.sin(math.pi * q * 0.9) * (1 - t), z0 + (7 + 31 * t) * s) for q in np.linspace(0, 1, 5)] for t in np.linspace(0, 1, 5)]
        skin(b, P if e > 0 else [r[::-1] for r in P], lambda i, j: np.where((i == 1)[..., None], np.array(WHITE), np.array(col)), rough=0.8, shade=1.0)


def airship(b, m, size, night):
    u = np.array((0.87, -0.49, 0.04))
    u /= np.linalg.norm(u)
    v = np.cross((0, 0, 1.0), u)
    v /= np.linalg.norm(v)
    w, s, g = np.cross(u, v), np.linspace(-1, 1, 23), np.linspace(0, 2 * math.pi, 25)
    rad = 0.30 * np.sqrt(np.clip(1 - s ** 2, 0, 1)) * (1 + 0.14 * s)
    P = np.array(m) + size * ((s)[:, None, None] * u + rad[:, None, None] * (np.cos(g)[None, :, None] * v + np.sin(g)[None, :, None] * w))
    skin(b, P, lambda i, j: np.where((((j + i // 2) // 3) % 4 == 0)[..., None], np.array(TEAL), np.where(((i > 16) | (i < 4))[..., None], np.array(ORANGE), np.array(CREAM))), rough=0.4, coat=0.4, shade=1.0)
    for d in (v, -v, w, -w):
        b.quad(np.array(m) + size * np.array([-u * 0.62 + d * 0.20, -u * 0.95 + d * 0.06, -u * 1.08 + d * 0.38, -u * 0.86 + d * 0.40]), ORANGE, rough=0.5, shade=1.0)
    t = math.atan2(u[1], u[0])
    b.box(np.array(m) - w * size * 0.41, (size * 0.40, size * 0.10, size * 0.10), NAVY, t, bottom=True, shade=1.0)
    for e in (-1, 1):
        b.box(np.array(m) - w * size * 0.375 + v * e * size * 0.052, (size * 0.34, size * 0.004, size * 0.035), (2.5, 1.7, 0.8) if night else (0.05, 0.08, 0.10), t, pattern=255 if night else 0, rough=0.1)


# ---- all together
def sides():
    return dict(W=frame(-300, 0, 0), S=frame(0, -296, math.pi / 2), E=frame(372, 0, math.pi))


def tall(b, at, u, d, w, h, kind, color, seed, night, top):
    """One house of the rows behind: at u, d the middle of its front; top says how it ends"""
    r, deep = b.rng, w * r_(b, 0.8, 1.1)
    if top == "point":
        z, s = 0, 1.0
        for i, q in enumerate((0.55, 0.27, 0.18)):
            block(b, at, u - w / 2 * s, u + w / 2 * s, d + (1 - s) * w / 2, d + deep - (1 - s) * w / 2, z, z + h * q, kind, color, seed + i, None, edge=1.4, trim=np.array(color) * 1.3 + 0.05)
            z, s = z + h * q, s * 0.70
        spire(b, at, u, d + deep / 2, z, w * 0.17, h * 0.30, (GOLD, COPPER, WHITE)[seed % 3])
        return
    block(b, at, u - w / 2, u + w / 2, d, d + deep, 0, h, kind, color, seed)
    if top == "green":
        garden(b, at, u - w / 2 + 3, u + w / 2 - 3, d + 2, d + deep - 3, h + 1.6, night)
    elif top == "crown":                                             # a steep roof of copper with windows
        q = [(u - w / 2, d), (u + w / 2, d), (u + w / 2, d + deep), (u - w / 2, d + deep)]
        i_ = [(a + (u - a) * 0.38, c + (d + deep / 2 - c) * 0.38) for a, c in q]
        for i in range(4):
            j = (i + 1) % 4
            b.quad([at(*q[i], h + 1.5), at(*q[j], h + 1.5), at(*i_[j], h + 1.5 + w * 0.42), at(*i_[i], h + 1.5 + w * 0.42)], COPPER if seed % 2 else (0.14, 0.15, 0.17), pattern=3, rough=0.6)
        b.quad([at(*q_, h + 1.5 + w * 0.42) for q_ in i_], GREY)
        for e in (-0.22, 0, 0.22):
            slab(b, at, u + e * w - w * 0.06, u + e * w + w * 0.06, d + 1, d + 9, h + 3, h + 3 + w * 0.17, CREAM)
            b.quad([at(u + e * w - w * 0.04, d + 0.8, h + 4), at(u + e * w + w * 0.04, d + 0.8, h + 4), at(u + e * w + w * 0.04, d + 0.8, h + 2 + w * 0.16), at(u + e * w - w * 0.04, d + 0.8, h + 2 + w * 0.16)], (1.5, 0.95, 0.4) if night else DARK, pattern=255 if night else 0, rough=0.1)
    elif top == "vault":
        t = np.linspace(0, math.pi, 9)
        P = [[at(u - w / 2 * math.cos(q), dd, h + 1.5 + w * 0.32 * math.sin(q)) for q in t] for dd in (d, d + deep)]
        skin(b, P, np.array(color) * 0.6 + 0.08, rough=0.4)
        for i in range(8):                                           # its round window: glass in frames
            (u0, z0), (u1, z1) = [(u - w / 2 * math.cos(q), h + 1.5 + w * 0.32 * math.sin(q)) for q in (t[i], t[i + 1])]
            paint(b, [at(u0, d, h + 1.5), at(u1, d, h + 1.5), at(u1, d, z1), at(u0, d, z0)], np.array(color) * 0.5 + 0.05, (i, i + 1), (0, 3), id=12)
    else:
        roof(b, at, u - w / 2, u + w / 2, d, d + deep, h + 1.7, top)


def r_(b, lo, hi):
    return float(b.rng.uniform(lo, hi))


def build(night=False):
    sky, ground = ((0.062, 0.080, 0.130), (0.13, 0.085, 0.045)) if night else ((0.46, 0.53, 0.63), (0.32, 0.25, 0.18))
    b, far = Builder(1000, sky, ground, 7), Builder(4000, sky, ground, 8)
    r, at = b.rng, sides()
    W, S, E = at["W"], at["S"], at["E"]

    # west: the corner with the dome, the street, the theatre, lofts
    corner_tower(b, W, -122, -50, night)
    theatre(b, W, 54, 158, night)
    for u0, u1, h, kind, col, seed in ((-180, -122, 74, PAINTED, OCHRE, 3), (-236, -180, 52, LOFT, BRICK, 8), (158, 214, 56, PAINTED, (0.05, 0.27, 0.29), 14), (214, 282, 80, LOFT, (0.44, 0.16, 0.07), 20)):
        block(b, W, u0, u1, 0, 62, 13, h, kind, col, seed)
        shops(b, W, u0 + 1, u1 - 1, 0, night, seed=seed)
    board(b, W, -230, -186, 63, 89, 1, 8, night)
    escape(b, W, 264, 24, 5, 11.2)
    tank(b, W(232, 14, 81.6), 1.15)
    garden(b, W, 160, 212, 1, 40, 57.6, night)
    roof(b, W, -180, -122, 0, 62, 75.6, "tank")
    board(b, W, 72, 136, 76, 112, 0, 66, night)                      # on the house behind the theatre
    block(b, W, 62, 150, 68, 120, 0, 65, LOFT, ROSE, 6)

    # south: painted houses, the clock at the end of the street, the hall of the market
    clock_tower(b, 0, -530, night)
    market_hall(b, S, -196, -54, night)
    for i, (u0, u1, h, kind, col) in enumerate(((52, 96, 57, PAINTED, OCHRE), (96, 136, 70, PAINTED, ROSE), (136, 182, 52, PAINTED, SAGE), (182, 238, 66, STONE, CREAM), (-258, -200, 70, LOFT, BRICK))):
        block(b, S, u0, u1, 0, 58, 13, h, kind, col, 4 + 5 * i)
        shops(b, S, u0 + 1, u1 - 1, 0, night, seed=7 + 3 * i)
        if i in (0, 2):                                              # a gable with steps, like an old house of merchants
            w = u1 - u0
            for k in range(4):
                slab(b, S, u0 + w * 0.12 * k, u1 - w * 0.12 * k, 0, 5, h + 5.5 * k, h + 5.5 * (k + 1), col)
                slab(b, S, u0 + w * 0.12 * k - 0.6, u1 - w * 0.12 * k + 0.6, -0.6, 5.6, h + 5.5 * (k + 1), h + 5.5 * (k + 1) + 1, CREAM, bottom=True)
            slab(b, S, (u0 + u1) / 2 - 3, (u0 + u1) / 2 + 3, -0.3, 0, h + 4, h + 13, (1.6, 1.0, 0.4) if night else DARK, pattern=255 if night else 0, rough=0.1)
        elif i != 4:
            roof(b, S, u0, u1, 0, 58, h + 1.7)
    garden(b, S, 184, 236, 1, 40, 67.6, night)
    escape(b, S, -229, 24, 4, 11.4)
    tank(b, S(-240, 14, 71.6), 1.1)
    # the round house in the south-west corner with the whale on it; in the south-east a tower with bands
    x, y = -322, -318
    rounded(b, x, y, 48, 0, 13, SHOP, np.array(ORANGE) * 0.5, 9, 20, (15, 13))
    b.lathe((x, y, 13), [(48.5, 0), (52, 0.6), (52, 2.6), (48.5, 3.2)], ORANGE, 40)
    rounded(b, x, y, 48, 16, 58, BANDS, CREAM, 13, 24, (12.6, 9.3))
    b.lathe((x, y, 58), [(48.5, 0), (51, 0.6), (51, 2.8), (46, 3), (0, 3.1)], CREAM, 40)
    t = np.linspace(-0.55, 2.1, 25)
    for i in range(24):
        f = lambda q, rr, z: (x + rr * math.cos(q), y + rr * math.sin(q), z)
        paint(b, [f(t[i], 57, 8.6), f(t[i + 1], 57, 8.6), f(t[i + 1], 48.4, 12.4), f(t[i], 48.4, 12.4)], ORANGE, (0, 2), (0, 1), id=6, shade=1.0)
        for z in (29, 38.5, 48):                                     # flowers on its balconies
            if i % 2 == 0:
                b.ball(f(t[i], 48.6, z - 0.4 + 0.02 * i), 1.9, [(0.12, 0.28, 0.04), (0.70, 0.07, 0.03), (0.16, 0.30, 0.04)][(i // 2) % 3], 6, squash=0.7, bumps=0.25, pattern=21)
    c = frame(x + 24, y + 24, math.pi / 4)
    board(b, c, -28, 28, 70, 102, 2, 0, night)

    # east: the railway, behind it lofts of brick
    b.sky, b.ground = b.sky * (1.25 if night else 1.45), b.ground * (1.5 if night else 2.1)                   # they never see the sun: the bright square lights them
    railway(b, night)
    for i, (u0, u1, h, kind, col, top) in enumerate(((52, 116, 78, LOFT, BRICK, "tank"), (116, 170, 79, PAINTED, OCHRE, None), (170, 240, 72, LOFT, (0.46, 0.22, 0.10), "tank"), (240, 300, 92, STONE, SAND, None), (-116, -52, 88, LOFT, (0.36, 0.09, 0.05), "tank"), (-172, -116, 68, PAINTED, TEAL, "green"))):
        block(b, E, u0, u1, 0, 60, 13, h, kind, col, 3 + 4 * i)
        shops(b, E, u0 + 1, u1 - 1, 0, night, seed=2 + 5 * i)
        if top == "green":
            garden(b, E, u0 + 2, u1 - 2, 1, 40, h + 1.7, night)
        else:
            roof(b, E, u0, u1, 0, 60, h + 1.7, top)
        if kind == LOFT:
            escape(b, E, u0 + 15, 24, int((h - 24) // 11) + 1, 11.2)
            escape(b, E, u1 - 15, 24, int((h - 24) // 11) + 1, 11.2)
    board(b, E, 121, 165, 90, 116, 3, 8, night)

    b.sky, b.ground = np.array(sky), np.array(ground)

    # rows behind: every house another one
    look = [(LOFT, BRICK, "tank"), (STONE, CREAM, "crown"), (PIERS, SAND, "point"), (BANDS, (0.50, 0.50, 0.47), "green"), (GLASS, (0.05, 0.30, 0.36), "vault"), (PAINTED, ROSE, "crown"), (PIERS, (0.30, 0.13, 0.08), "point"), (STONE, OCHRE, None), (LOFT, (0.48, 0.24, 0.12), "tank"), (GLASS, (0.07, 0.22, 0.40), None), (BANDS, (0.52, 0.30, 0.16), "vault"), (STONE, TEAL, "point")]
    k = 0
    for name, d, us in (("W", 150, (-255, -190, -118, 192, 262)), ("W", 270, (-330, -215, -100, 98, 290)), ("W", 420, (-420, -290, -160, 175, 280)), ("S", 96, (170, 240)), ("S", 330, (-330, -210, -70, 60, 170, 285)), ("S", 110, (-262, -200, -140)),
                        ("E", 110, (-140, -80, 80, 145, 210, 275)), ("E", 230, (-205, -95, 100, 210, 320)), ("E", 390, (-190, 95, 190, 300, 420))):
        for u in us:
            kind, col, top = look[k % len(look)]
            dist = 330 + d
            w, h = r_(b, 52, 66) * (1 + d / 900), dist * r_(b, 0.19, 0.26)
            tall(b, at[name], u + r_(b, -6, 6), d + r_(b, -10, 10), w, h, kind, np.array(col) * r_(b, 0.9, 1.1), k * 5 + 1, night, top)
            k += 1

    # the towers that are seen from everywhere
    glass_tower(b, -610, 205, 0.18, 92, 235, (0.05, 0.27, 0.36), 4, night)
    deco_tower(b, -760, -70, 0, 1.05, (0.52, 0.33, 0.17), night, 3)
    deco_tower(b, 545, -545, 0.4, 0.98, (0.46, 0.17, 0.085), night, 11, COPPER)
    glass_tower(b, -430, -520, 0.7, 84, 205, (0.08, 0.20, 0.34), 9, night)
    x, y = 720, -60                                                  # a round one with a crown
    rounded(b, x, y, 44, 0, 205, PIERS, (0.50, 0.42, 0.30), 6, 20, (13.8, 14))
    b.lathe((x, y, 205), [(44, 0), (47, 2), (47, 6), (36, 7)], CREAM, 24)
    rounded(b, x, y, 34, 211, 232, PIERS, (0.50, 0.42, 0.30), 2, 16, (13, 21))
    b.lathe((x, y, 232), [(35, 0), (36, 3), (30, 12), (16, 21), (3, 25), (1.5, 50), (0, 51)], GOLD, 20, rough=0.35)

    # the shore of the river: a wall, a rail, trees, stalls, a place for boats
    for x in np.arange(-990, 300, 30.0):
        paint(b, [(x + 30, 338, -2), (x, 338, -2), (x, 338, 2.2), (x + 30, 338, 2.2)], (0.40, 0.33, 0.24), (0, 5), (0, 2), id=13)
        b.box((x + 15, 336.5, 0), (30, 4, 2.4), (0.46, 0.39, 0.29), 0)
        if abs(x) < 480:
            for h in (4.6, 6.8):
                b.bar((x, 336.5, h), (x + 30, 336.5, h), 0.25, TEAL, 4)
            for q in range(6):
                b.bar((x + 5 * q, 336.5, 2), (x + 5 * q, 336.5, 6.8), 0.2, TEAL, 3)
            b.box((x, 336.5, 2), (1.6, 1.6, 6), TEAL, 0)
            b.ball((x, 336.5, 8.6), 0.9, GOLD, 6, rough=0.3)
    for i, x in enumerate((-262, -214, -120, -40, 48, 128, 210)):
        planter(b, x, 300 + 5 * (i % 2), r_(b, 24, 30), night)
        bench(b, x + 21, 306, -math.pi / 2)
    for i, (x, y, t) in enumerate(((228, 262, -2.3), (196, 278, -1.9), (262, 236, -2.6), (160, 284, -1.75))):
        stall(b, x, y, t, CLOTH[(i * 2) % 6], night, i)
    kiosk(b, 88, 286, TEAL, night)
    kiosk(b, -78, 284, RED, night)
    q = [(-250, 322), (-170, 322), (-85, 322), (0, 322), (85, 322), (170, 322), (250, 322)]
    for i, (p, c) in enumerate(zip(q, q[1:])):
        globes(b, (*p, 17), (*c, 17), 4, night)
    b.box((40, 372, 1.5), (34, 70, 1.6), (0.33, 0.19, 0.09), 0, bottom=True, pattern=3)            # a landing stage
    for sx in (-15, 15):
        for y in (345, 370, 400):
            b.cylinder((40 + sx, y, -2), 1.4, 9, (0.24, 0.13, 0.06), 6, pattern=3)

    # in the corners of the square: a fountain, a place for buses
    fountain(b, -222, 206, 1.0, night)
    for i in range(6):
        a = i * math.pi / 3 + 0.3
        if (-222 + 40 * math.cos(a)) < -196 or 206 + 40 * math.sin(a) > 214:
            b.ball((-222 + 36 * math.cos(a), 206 + 36 * math.sin(a), 1.2), 2.6, (0.12, 0.26, 0.04), 8, squash=0.8, bumps=0.2, pattern=21)
    bus(b, -224, -238, 0.0, RED, night)
    bus(b, 176, -240, math.pi, NAVY, night)
    bus(b, 246, 120, math.pi / 2, (0.02, 0.28, 0.30), night, False)
    bus(b, -246, -128, -math.pi / 2, ORANGE, night, False)
    for x, y, t in ((-150, -238, 0), (-60, -240, 0), (96, -218, math.pi), (120, -238, math.pi), (246, 40, math.pi / 2), (246, -76, math.pi / 2), (-246, -20, -math.pi / 2), (-246, 96, -math.pi / 2), (-90, 238, math.pi), (30, 240, math.pi), (238, 178, 1.9)):
        taxi(b, x, y, t, night)
    for s in (-1, 1):                                                # cars that wait and drive in the streets
        for lane in (-1, 1):
            for u in np.arange(290, 860, 17.0):
                for o in (37, 15):
                    if r.random() < (0.50 if o == 37 else 0.16):
                        y = lane * o
                        if not (s > 0 and 318 < u < 346):
                            b.toy_car((s * u, y, 0), 0 if lane < 0 else math.pi, np.array(CLOTH[r.integers(6)]) if r.random() < 0.75 else np.array(WHITE), 1.0 if night and (o == 15 or r.random() < 0.2) else 0.0)
    for lane in (-1, 1):
        for u in np.arange(290, 480, 17.0):
            if r.random() < 0.6:
                b.toy_car((lane * 37, -u, 0), math.pi / 2 * lane, np.array(CLOTH[r.integers(6)]), 1.0 if night and r.random() < 0.3 else 0.0)
    bus(b, -372, 16, math.pi, TEAL, night)
    bus(b, 412, -15, 0, RED, night)

    # pavement: kerbs, lamps, traffic lights, trees in tubs, people
    stone = (0.46, 0.41, 0.33)
    for s in (-1, 1):
        for a0, a1 in ((46, 262),):
            m, l = (a0 + a1) / 2, a1 - a0
            b.box((s * m, -253, 0), (l, 2.4, 1.1), stone, 0, pattern=3)
            for e in (-1, 1):
                b.box((e * 263, s * m * 0.97, 0), (2.4, l * 0.95, 1.1), stone, 0, pattern=3)
    b.box((0, 253, 0), (524, 2.4, 1.1), stone, 0, pattern=3)
    for x, y in lamps():
        lamp(b, x, y, night)
    for sx in (-1, 1):
        traffic_light(b, sx * 50, -258, sx, -1)
        for sy in (-1, 1):
            traffic_light(b, sx * 268, sy * 50, sx, sy)
    for i, (x, y) in enumerate([(-272, -178), (-272, -100), (-272, 178), (-262, 262), (274, -178), (-168, -264), (-92, -264), (240, -266), (96, -266), (168, -266)]):
        planter(b, x, y, r_(b, 21, 26), night, 4.2)
    for i, (x, y, t) in enumerate(((-276, -118, 0), (-276, 200, 0), (-110, -268, math.pi / 2), (150, -268, math.pi / 2))):
        bench(b, x, y, t)
    for i in range(92):
        side = i % 4
        u = r.uniform(54, 245) * r.choice((-1, 1))
        x, y = [(-r.uniform(268, 286), u), (u, -r.uniform(258, 282)), (r.uniform(268, 308), u), (u, r.uniform(258, 330))][side]
        if min(math.hypot(x - 88, y - 286), math.hypot(x + 78, y - 284)) < 13 or (side == 2 and u > 80):
            continue
        person(b, x, y, 0, np.array(CLOTH[r.integers(6)]) if r.random() < 0.7 else np.array(CREAM), r.uniform(0, 6.28), 5.0)
    # strings of lamps and little flags over the streets and the square's edges
    for x in (-300, -350, -400):
        globes(b, (x, -52, 34), (x, 52, 34), 7, night, 6)
    cols = [RED, CREAM, TEAL, GOLD, NAVY, ORANGE]
    for y in (-300, -345, -390):
        bunting(b, (-52, y, 38), (52, y, 38), 7, cols)
    for u in (62, 108, 154, 200):
        flag(b, *W(u, -3, 24 if u in (108, 154) else 17), 15, (cols[u % 6], CREAM), 0.8, 0.2) if u == 200 else None

    # ---- far away: the bridge, boats, the other shore, the skyline
    for y0, y1, n in ((339, 700, 1), (700, 1100, 1), (1100, 1520, 1)):       # the water rises a little to the far shore, so that it is seen from low down
        for x in np.arange(-3600, 1100, 470.0):
            far.quad([(x, y0, water(y0)), (x + 470, y0, water(y0)), (x + 470, y1, water(y1)), (x, y1, water(y1))], (0.02, 0.18, 0.22), pattern=41, id=14, shade=1.0)
    bridge(far, night)
    steamer(far, 150, 640, math.pi * 0.96, 1.35, night, water(640))
    f = far.rng
    for x, y, s, one, two in ((-230, 610, 1.6, ORANGE, WHITE), (-420, 820, 1.9, TEAL, GOLD), (480, 900, 1.8, RED, WHITE), (20, 1000, 1.7, WHITE, NAVY), (-60, 480, 1.0, GOLD, RED)):
        sail(far, x, y, s, one, two)
    a = np.arange(-3600, 3601, 150.0)                                # the land on the other side
    for x in a:
        shore = 1440 + 60 * math.sin(x * 0.0021)
        far.quad([(x, shore, 52), (x + 150, shore, 52), (x + 150, 3500, 60), (x, 3500, 60)], (0.10, 0.17, 0.05), pattern=3, shade=1.0)
        far.quad([(x, shore, 30), (x + 150, shore, 30), (x + 150, shore, 54), (x, shore, 54)], (0.40, 0.33, 0.24))
    far.quad([(860, 338, 3), (3600, 338, 3), (3600, 1500, 56), (1010, 1500, 56)], (0.12, 0.17, 0.06), pattern=3, shade=1.0)       # and where the bridge begins
    far.quad([(860, 338, -3), (1010, 1500, 40), (1010, 1500, 56), (860, 338, 3)], (0.40, 0.33, 0.24))
    for k in range(230):
        x = f.uniform(-2300, 1500)
        h = f.uniform(28, 52)
        far.ball((x, 1480 + 60 * math.sin(x * 0.0021) + f.uniform(0, 90), 52 + h * 0.4), h * 0.55, np.array(GREENS[f.integers(4)]) * f.uniform(0.7, 1.1), 8, bumps=0.22, pattern=21, rough=0.9, shade=0.9)
    t = np.linspace(0, 2 * math.pi, 145)                             # hills on the horizon
    high = 150 + 90 * np.sin(3 * t + 1) + 60 * np.sin(7 * t) + 26 * np.sin(17 * t + 2)
    ring = lambda q, z: np.stack([q * np.cos(t), q * np.sin(t), z + 0 * t], 1)
    skin(far, [ring(3000, -5), ring(3200, np.maximum(high, 25) * 0.7), ring(3450, np.maximum(high, 25))][::1], (0.10, 0.17, 0.12), pattern=22, shade=0.9)
    walls = [(0.72, 0.52, 0.28), (0.60, 0.36, 0.15), (0.62, 0.24, 0.07), (0.70, 0.58, 0.38), (0.03, 0.34, 0.34), (0.05, 0.26, 0.42), (0.74, 0.36, 0.05), (0.20, 0.44, 0.42)]
    n = 0
    while n < 175:
        ang, q = f.uniform(0, 2 * math.pi), f.uniform(1050, 2700)
        x, y = q * math.cos(ang), q * math.sin(ang)
        if (y > 300 and y < 1640 and x < 1080) or (y > 300 and x > 900 and f.random() < 0.4) or abs(y) < 95 or (abs(x) < 95 and y < 0) or (y > 0 and 560 < y < 800 and x < 1250):
            continue
        w, h = f.uniform(75, 135), q * f.uniform(0.07, 0.17) + (q * f.uniform(0.05, 0.13) if f.random() < 0.22 else 0)
        if y > 1300:
            h *= 0.62
        col, sd = np.array(walls[f.integers(8)]) * (0.98, 0.94, 0.86) + (0.02, 0.02, 0.01), int(f.integers(32))
        g = frame(x, y, math.atan2(-y, -x) + f.uniform(-0.4, 0.4))
        h = h + (52 if y > 1300 else 0)
        w2, z = w / 2, h
        kind = GLASS if sd % 7 == 0 else FAR
        block(far, g, -w2, w2, -w2, w2, 0, h, kind, col, sd, (14, 16), edge=0.4, back=False)
        if sd % 3 == 0:
            block(far, g, -w2 * 0.68, w2 * 0.68, -w2 * 0.68, w2 * 0.68, h, h * 1.32, kind, col, sd + 1, (14, 16), edge=0.4, back=False)
            z = h * 1.32
        if sd % 6 == 0:
            spire(far, g, 0, 0, z, w * 0.26, h * 0.45, (GOLD, COPPER)[sd % 2])
        elif sd % 5 == 0:
            far.cone(g(0, 0, z), w * 0.5 * (0.68 if sd % 3 == 0 else 1), w * 0.6, COPPER, 4, smooth=False, turn=0.78)
        elif sd % 16 == 1:
            tank(far, g(0, 0, z + 2), 3.0)
        n += 1
    if night:
        for a in far.v:                                              # the glow of the town on its towers
            if a["stuff"][0, 2] == 40:
                z = a["pos"][:, 2].astype(np.float32) / 32767 * 4000
                a["light"][:, :3] += (np.exp(-z / 130)[:, None] * (0.10, 0.062, 0.03)).astype(np.float16)
    else:
        for a in far.v:                                              # by day: what the sunny river throws back at the houses of the other shore, which look away from the sun
            if a["stuff"][0, 2] == 40 and a["pos"][0, 1] / 32767 * 4000 > 1200:
                a["light"][:, :3] += np.array((0.34, 0.235, 0.10), np.float16)
    first = len(far.v)
    airship(far, (-480.0, 1650.0, 352.0), 210, night)
    if night:
        for a in far.v[first:]:                                      # it is lit from the town below
            if a["stuff"][0, 2] != 255:
                z = a["pos"][:, 2].astype(np.float32) / 32767 * 4000
                a["light"][:, :3] += (np.clip((415 - z) / 130, 0.05, 1)[:, None] ** 1.5 * (0.24, 0.17, 0.10)).astype(np.float16)
    far.sky_ball()

    pools = []
    if night:
        warm = np.array((1.30, 0.80, 0.36))
        pools = [(x, y, 34.0, tuple(warm)) for x, y in lamps()] + [(-278, 106, 62.0, (1.5, 0.75, 0.28)), (124, -270, 60.0, (0.8, 0.50, 0.22)), (210, 264, 44.0, (0.8, 0.5, 0.2)), (-222, 206, 34.0, (0.5, 0.42, 0.26))]
        pools += [(sx * 60, sy * 60, 95.0, (0.30, 0.26, 0.20)) for sx in (-1, 1) for sy in (-1, 1)]
        spots = [(x, y, 14.0, 26.0, warm * 0.55) for x, y in lamps()] + [(-275, 106, 14.0, 42.0, warm * 0.9), (125, -290, 12.0, 45.0, warm * 0.6), (210, 264, 12.0, 30.0, warm * 0.7), (-222, 206, 12.0, 26.0, warm * 0.6)]
        for a in b.v:                                                # and what the lamps do to walls, trees and people
            if a["stuff"][0, 2] == 255:
                continue
            p, add = a["pos"][:, :3].astype(np.float32) / 32767 * 1000, 0
            c = p.mean(0)
            for x, y, z, q, col in spots:
                if abs(c[0] - x) + abs(c[1] - y) < 4 * q:
                    add = add + np.exp(-((p - (x, y, z)) ** 2).sum(1) / (q * q))[:, None] * col
            if not np.isscalar(add):
                a["light"][:, :3] += add.astype(np.float16)
    return dict(near=b.mesh(), far=far.mesh(), light=np.array(sky), pools=pools)
