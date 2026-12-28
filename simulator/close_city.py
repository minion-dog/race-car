"""What stands close around the board in the city: row 0 small things of the pavement, row 1 corners of a park, stalls, cars and stops, row 2 whole houses, parks and a building site.

Every piece stands on z = 0 around its middle and looks to -y. F(u, d, z) = a place on it: u to the right, d to the back. n = True: it is night. A piece gives back its pools of light"""
import math

import numpy as np

from build3d import Builder
import place_city as C
from place_city import BRICK, SAND, CREAM, TEAL, NAVY, OCHRE, ROSE, SAGE, RED, GOLD, WHITE, ORANGE, GREY, DARK, IRON, COPPER, CLOTH, GREENS, LOFT, STONE, GLASS, PIERS, PAINTED, BANDS, slab, block, paint, picture, person, leaves, disc, skin

LAWN, SANDY, WOOD, BROWN, PAVE = (0.15, 0.30, 0.045), (0.62, 0.45, 0.24), (0.34, 0.17, 0.06), (0.30, 0.125, 0.065), (0.50, 0.43, 0.33)
WARM = (1.15, 0.70, 0.31)
V = np.array


# ---- helpers
def spot(x=0.0, y=0.0, turn=0.0, up=0.0):
    """A frame like those of place_city: turn = 0 looks to the paper"""
    return C.frame(x, y, turn - math.pi / 2, up)


def lit(n, on, off):
    """A colour that shines by itself at night only"""
    return dict(color=on if n else off, pattern=255 if n else 0, rough=0.2)


def oval(w, d, x=0.0, y=0.0, p=3.0, parts=30, wob=0.0):
    """A closed way around: p = 2 a circle, more = like a rectangle with round corners; wob = how uneven"""
    t = np.linspace(0, 2 * math.pi, parts, endpoint=False) + 0.05
    c, s, r = np.cos(t), np.sin(t), 1 + wob * np.sin(3 * t + 1) + wob * 0.6 * np.sin(5 * t + 2)
    return np.stack([x + w / 2 * np.sign(c) * np.abs(c) ** (2 / p) * r, y + d / 2 * np.sign(s) * np.abs(s) ** (2 / p) * r], 1)


def patch(b, pts, z, color, rim=None, wide=0.7, z0=0.0, pattern=3, id=0, **k):
    """A thin piece of ground, with a stone edge when rim is a colour"""
    m, n = pts.mean(0), len(pts)
    up = np.tile((0, 0, 1.0), (n + 1, 1))
    b.add(np.vstack([[*m, z], np.column_stack([pts, np.full(n, z)])]), up, [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)], color, pattern=pattern, id=id, **{"rough": 0.9, "shade": 1.0, **k})
    out = pts
    if rim is not None:
        v = pts - m
        out = pts + v / np.linalg.norm(v, axis=1)[:, None] * wide
    for i in range(n):
        j = (i + 1) % n
        h = z if rim is None else z + 0.22
        b.quad([(*out[i], z0), (*out[j], z0), (*out[j], h), (*out[i], h)], np.array(color) * 0.8 if rim is None else rim, pattern=3)
        if rim is not None:
            b.quad([(*pts[i], h), (*out[i], h), (*out[j], h), (*pts[j], h)], rim, pattern=3, shade=1.0)


def pod(b, p, q, r, color, n=8, flat=1.0, **k):
    """A long ball from p to q (bodies of animals, leaves, balloons)"""
    p, q = V(p, float), V(q, float)
    m, L = (p + q) / 2, np.linalg.norm(q - p) / 2
    d = (q - p) / (2 * L)
    u = np.cross((0, 0, 1.0), d) if abs(d[2]) < 0.95 else V((1.0, 0, 0))
    u /= np.linalg.norm(u)
    w, a, g = np.cross(d, u), np.linspace(0, math.pi, n // 2 + 1), np.linspace(0, 2 * math.pi, n + 1)
    ring = np.cos(g)[:, None] * u * flat + np.sin(g)[:, None] * w
    P = m - d * (L * np.cos(a))[:, None, None] + (r * np.sin(a))[:, None, None] * ring[None]
    N = -d * (np.cos(a) / L)[:, None, None] + (np.sin(a) / r)[:, None, None] * ring[None]
    f = np.arange((n // 2) * (n + 1)).reshape(n // 2, n + 1)[:, :-1].ravel()
    b.add(P.reshape(-1, 3), N.reshape(-1, 3), np.concatenate([np.stack([f, f + 1, f + n + 2], 1), np.stack([f, f + n + 2, f + n + 1], 1)]), color, **k)


def way(b, dots, r, color, n=5, **k):
    for p, q in zip(dots, dots[1:]):
        b.bar(p, q, r, color, n, **k)


def bow(m, u, w, r, a0=0.0, a1=2 * math.pi, parts=10):
    """Places on a circle around m in the plane of u and w"""
    m, u, w = V(m, float), V(u, float), V(w, float)
    return [m + r * (math.cos(t) * u + math.sin(t) * w) for t in np.linspace(a0, a1, parts + 1)]


def wheel(b, F, u, d, r, out=-1, wide=0.6):
    """A wheel on the side of a car; out = -1: its face looks to the front of F"""
    a, c = V(F(u, d, r)), V(F(u, d - out * wide, r))
    nn = a - c
    b.bar(c, a, r, (0.02, 0.02, 0.02), 12, rough=0.85)
    disc(b, a, nn, r, (0.025, 0.025, 0.025), 12, rough=0.8)
    disc(b, a + nn * 0.04, nn, r * 0.58, (0.55, 0.55, 0.56), 8, rough=0.3)


def tree(b, x, y, h, color, kind="round", z=0.0, lights=0):
    """kind: round, tall (a poplar), ball (cut round), low (broad crown)"""
    trunk = (0.15, 0.09, 0.05)
    if kind == "round":
        C.tree(b, x, y, z, h, color, lights)
    elif kind == "tall":
        b.cylinder((x, y, z), h * 0.03, h * 0.2, trunk, 6)
        for i, (f, r) in enumerate(((0.30, 0.135), (0.50, 0.15), (0.70, 0.12), (0.87, 0.075))):
            b.ball((x + b.rng.uniform(-1, 1) * h * 0.012, y, z + f * h), h * r, V(color) * (0.8 + 0.13 * i), 8, squash=1.35, bumps=0.15, pattern=21, rough=0.9)
    elif kind == "ball":
        b.cylinder((x, y, z), h * 0.03, h * 0.6, trunk, 6)
        b.ball((x, y, z + h * 0.74), h * 0.26, color, 12, bumps=0.06, pattern=21, rough=0.9)
    else:
        b.cylinder((x, y, z), h * 0.045, h * 0.5, trunk, 6, r2=h * 0.03)
        for i in range(5):
            a = i * 1.2566 + 0.4
            b.bar((x, y, z + h * 0.42), (x + h * 0.2 * math.cos(a), y + h * 0.15 * math.sin(a), z + h * 0.62), h * 0.016, trunk, 4)
            b.ball((x + h * 0.27 * math.cos(a), y + h * 0.18 * math.sin(a), z + h * (0.68 + 0.05 * (i % 2))), h * 0.21, V(color) * b.rng.uniform(0.85, 1.15), 10, squash=0.75, bumps=0.2, pattern=21, rough=0.9)
        b.ball((x, y, z + h * 0.82), h * 0.24, V(color) * 1.15, 10, squash=0.75, bumps=0.2, pattern=21, rough=0.9)
        for _ in range(lights):
            a = b.rng.uniform(0, 6.28)
            b.ball((x + 0.40 * h * math.cos(a), y + 0.30 * h * math.sin(a), z + b.rng.uniform(0.52, 0.66) * h), 0.35, (4.0, 2.4, 0.9), 4, pattern=255)


def flowers(b, x, y, w, d, z, colors, count=8, r=0.75, n=4):
    """A bed: dots of colour between green"""
    b.ball((x, y, z), 1.0, GREENS[0], 8, pattern=21, squash=0.5)
    a = b.v[-1]
    p = a["pos"][:, :2].astype(float) / 32767 * b.extent
    a["pos"][:, 0], a["pos"][:, 1] = np.round((x + (p[:, 0] - x) * w / 2) / b.extent * 32767), np.round((y + (p[:, 1] - y) * d / 2) / b.extent * 32767)
    for i in range(count):
        t, q = i * 2.39996, math.sqrt((i + 0.5) / count) * 0.88
        b.ball((x + w / 2 * q * math.cos(t), y + d / 2 * q * math.sin(t), z + 0.5 * math.sqrt(max(1 - q * q, 0)) + r * 0.45), r, V(colors[i % len(colors)]) * b.rng.uniform(0.85, 1.15), n + 2 * (r > 0.9), pattern=21, rough=0.8)


def blooms(b, x, y, w, d, z, colors, count, r=0.75, high=1.3):
    """Flowers for things near the car: open stars with a yellow heart on a cushion of leaves"""
    b.ball((x, y, z), 1.0, GREENS[2], 10, pattern=21, squash=high * 0.8, bumps=0.12)
    a = b.v[-1]
    p = a["pos"][:, :2].astype(float) / 32767 * b.extent
    a["pos"][:, 0], a["pos"][:, 1] = np.round((x + (p[:, 0] - x) * w / 2) / b.extent * 32767), np.round((y + (p[:, 1] - y) * d / 2) / b.extent * 32767)
    for i in range(count):
        t, q = i * 2.39996, math.sqrt((i + 0.4) / count) * 0.95
        m = V((x + w / 2 * q * math.cos(t), y + d / 2 * q * math.sin(t), z + high * math.sqrt(max(1 - q * q, 0.05))))
        up = V((q * math.cos(t) * 1.3, q * math.sin(t) * 1.3, 0.8))
        up /= np.linalg.norm(up)
        u = np.cross(up, (0.3, 0.9, 0.1))
        u /= np.linalg.norm(u)
        v, g = np.cross(up, u), np.linspace(0, 2 * math.pi, 10, endpoint=False)
        k = r * b.rng.uniform(0.85, 1.15)
        ring = [m + up * 0.30 * k + (np.cos(s) * u + np.sin(s) * v) * k * (1.0 if j % 2 else 0.62) for j, s in enumerate(g)]
        c = V(colors[i % len(colors)]) * b.rng.uniform(0.85, 1.1)
        b.add([m] + ring, [up] + [up * 0.8 + (h - m) * 0.4 / k for h in ring], [(0, 1 + j, 1 + (j + 1) % 10) for j in range(10)], np.vstack([c * 0.55] + [c] * 10), rough=0.7, shade=1.0)
        disc(b, m + up * 0.24 * k, up, k * 0.27, GOLD if c[1] < 0.4 else (0.35, 0.15, 0.03), 6)

def lamp(b, x, y, h, n, arms=1):
    """A lantern of iron; arms = 2: two that hang"""
    b.lathe((x, y, 0), [(h * 0.055, 0), (h * 0.05, h * 0.05), (h * 0.022, h * 0.10), (h * 0.016, h * 0.86)], IRON, 6, rough=0.4)
    glow, day = (8.0, 5.2, 2.3), (0.85, 0.78, 0.60)
    if arms == 1:
        b.lathe((x, y, h * 0.86), [(h * 0.02, 0), (h * 0.045, h * 0.085)], n=6, **lit(n, glow, day))
        b.cone((x, y, h * 0.945), h * 0.062, h * 0.055, IRON, 6)
    else:
        for e in (-1, 1):
            way(b, bow((x + e * h * 0.09, y, h * 0.84), (-e, 0, 0), (0, 0, 1), h * 0.09, 0, 2.6, 5), h * 0.012, IRON, 4)
            b.ball((x + e * h * 0.165, y, h * 0.845), h * 0.045, n=8, **lit(n, glow, day))
            b.cone((x + e * h * 0.165, y, h * 0.875), h * 0.055, h * 0.035, IRON, 6)


def parasol(b, x, y, z, r, one, two, n=10, h=1.6):
    b.bar((x, y, 0), (x, y, z + h), 0.2, WHITE, 4)
    t = np.linspace(0, 2 * math.pi, n + 1)
    for i in range(n):
        p, q = (x + r * math.cos(t[i]), y + r * math.sin(t[i]), z), (x + r * math.cos(t[i + 1]), y + r * math.sin(t[i + 1]), z)
        nn = np.cross(V(q) - p, V((x, y, z + h)) - p)
        b.add([p, q, (x, y, z + h)], [nn] * 3, [(0, 1, 2)], one if i % 2 else two, rough=0.8, shade=1.0)
        b.quad([(p[0], p[1], z - 0.7), (q[0], q[1], z - 0.7), q, p], one if i % 2 else two, rough=0.8, shade=0.9)


def table(b, x, y, cloth=CREAM, chairs=2, turn=0.0, h=2.9):
    b.cylinder((x, y, 0), 0.22, h, IRON, 5)
    b.cylinder((x, y, h), 1.7, 0.28, cloth, 10, rough=0.4)
    b.ball((x + 0.4, y, h + 0.6), 0.35, (0.75, 0.10, 0.04), 4)
    for i in range(chairs):
        a = turn + i * 2 * math.pi / chairs
        g = spot(x + 2.9 * math.cos(a), y + 2.9 * math.sin(a), a + math.pi / 2 + math.pi)
        slab(b, g, -0.85, 0.85, -0.8, 0.8, 1.6, 1.85, WOOD)
        slab(b, g, -0.85, 0.85, -0.95, -0.75, 1.8, 3.8, WOOD)
        for u in (-0.7, 0.7):
            b.bar(g(u, -0.7, 0), g(u, -0.7, 1.7), 0.1, IRON, 3)
            b.bar(g(u, 0.7, 0), g(u, 0.7, 1.7), 0.1, IRON, 3)


def fence(b, p, q, h=3.0, step=1.6, color=IRON, r=0.11):
    """A low fence of iron"""
    p, q = V((*p, 0.0)), V((*q, 0.0))
    m = max(int(np.linalg.norm(q - p) / step), 1)
    for z in (h * 0.25, h * 0.85):
        b.bar(p + (0, 0, z), q + (0, 0, z), r, color, 3)
    for t in np.linspace(0, 1, m + 1):
        a = p + (q - p) * t
        b.bar(a, a + (0, 0, h), r, color, 3)


def hedge(b, x0, x1, y0, y1, h, z=0.0, color=GREENS[2]):
    slab(b, spot(), x0, x1, y0, y1, z, z + h, V(color) * 1.1, pattern=21, rough=0.9)
    m = max(int((x1 - x0) / 5.2), 1)
    for i in range(m):                                               # not quite even on top
        b.ball((x0 + (i + 0.5) * (x1 - x0) / m, (y0 + y1) / 2, z + h - 0.2), 1.0 + min(y1 - y0, 2) * 0.3, V(color) * b.rng.uniform(1.1, 1.4), 6, squash=0.45, bumps=0.2, pattern=21)


def door(b, F, u, w, h, col, n, z=0.0, d=0.0):
    slab(b, F, u - w / 2 - 0.5, u + w / 2 + 0.5, d - 0.5, d, z, z + h + 0.6, CREAM)
    slab(b, F, u - w / 2, u + w / 2, d - 0.7, d, z, z + h, col, rough=0.4)
    slab(b, F, u - w * 0.32, u + w * 0.32, d - 0.8, d, z + h * 0.45, z + h * 0.9, **lit(n, (1.7, 1.0, 0.40), (0.06, 0.07, 0.08)))
    b.ball(F(u + w * 0.34, d - 0.9, z + h * 0.38), 0.25, GOLD, 4, rough=0.3)


def dog(b, x, y, turn, color, s=1.0):
    F0 = spot(x, y, turn)
    F = lambda u, d, z: F0(u * s, d * s, z * s)                       # it walks to +u
    pod(b, F(-1.0, 0, 1.25), F(1.0, 0, 1.35), 0.42 * s, color, 6)
    pod(b, F(0.7, 0, 1.5), F(1.3, 0, 2.1), 0.27 * s, color, 6)
    pod(b, F(0.95, 0, 2.1), F(1.95, 0, 1.95), 0.27 * s, color, 6)
    for e in (-1, 1):
        pod(b, F(1.1, e * 0.24, 2.3), F(1.15, e * 0.36, 1.7), 0.12 * s, V(color) * 0.5, 4)
        for u in (-0.7, 0.7):
            b.bar(F(u, e * 0.22, 1.2), F(u + 0.15 * e, e * 0.22, 0), 0.12 * s, color, 4)
    b.bar(F(-0.9, 0, 1.4), F(-1.6, 0, 2.1), 0.1 * s, color, 3)


def pigeon(b, x, y, turn, eats=False, color=(0.20, 0.23, 0.28)):
    F = spot(x, y, turn)
    pod(b, F(-0.75, 0, 0.85), F(0.55, 0, 0.75 if eats else 1.05), 0.36, color, 6)
    pod(b, F(-1.35, 0, 0.8), F(-0.4, 0, 0.9), 0.16, V(color) * 0.6, 4)
    h = F(0.75, 0, 0.55) if eats else F(0.55, 0, 1.5)
    b.bar(F(0.35, 0, 0.9), h, 0.17, (0.05, 0.22, 0.17), 5)
    b.ball(h, 0.22, V(color) * 0.8, 6)
    b.bar(h, V(h) + V(F(0.35, 0, -0.08)) - V(F(0, 0, 0)), 0.06, ORANGE, 3)
    for e in (-0.14, 0.14):
        b.bar(F(0, e, 0), F(0, e, 0.6), 0.05, ORANGE, 3)


def bike(b, x, y, turn, color):
    F = spot(x, y, turn)
    X, Z = V(F(1, 0, 0)) - V(F(0, 0, 0)), V((0, 0, 1.0))
    for u in (-1.75, 1.75):
        way(b, bow(F(u, 0, 1.3), X, Z, 1.25, parts=9), 0.13, (0.03, 0.03, 0.03), 3)
        for a in (0.4, 1.45, 2.5):
            d = (X * math.cos(a) + Z * math.sin(a)) * 1.2
            b.bar(V(F(u, 0, 1.3)) - d, V(F(u, 0, 1.3)) + d, 0.035, GREY, 3)
    J = {k: F(*q) for k, q in dict(back=(-1.75, 0, 1.3), foot=(-0.2, 0, 1.2), seat=(-0.75, 0, 2.7), head=(1.15, 0, 2.9), front=(1.75, 0, 1.3), top=(-0.85, 0, 3.1), bar=(1.0, 0, 3.4)).items()}
    for p, q in (("back", "foot"), ("back", "seat"), ("foot", "seat"), ("foot", "head"), ("seat", "head"), ("head", "front"), ("seat", "top"), ("head", "bar")):
        b.bar(J[p], J[q], 0.12, color, 4, rough=0.3)
    pod(b, F(-1.3, 0, 3.15), F(-0.4, 0, 3.2), 0.24, DARK, 4)
    b.bar(F(0.95, -0.8, 3.45), F(0.95, 0.8, 3.45), 0.1, DARK, 4)


def scooter(b, x, y, turn, color, n):
    """A small motor scooter that drives to +u"""
    F = spot(x, y, turn)
    for u in (-1.6, 1.7):
        b.bar(F(u, -0.28, 0.7), F(u, 0.28, 0.7), 0.7, (0.02, 0.02, 0.02), 10, rough=0.8)
        for e in (-1, 1):
            disc(b, F(u, e * 0.29, 0.7), V(F(0, e, 0)) - V(F(0, 0, 0)), 0.7, (0.02, 0.02, 0.02), 10)
            disc(b, F(u, e * 0.31, 0.7), V(F(0, e, 0)) - V(F(0, 0, 0)), 0.36, (0.6, 0.6, 0.6), 6)
    pod(b, F(-2.5, 0, 1.5), F(-0.1, 0, 1.5), 0.75, color, 8, rough=0.25, coat=0.8)
    slab(b, F, -0.6, 1.2, -0.5, 0.5, 0.65, 0.95, color, rough=0.3)
    b.quad([F(1.0, 0.65, 0.8), F(1.0, -0.65, 0.8), F(1.35, -0.55, 3.0), F(1.35, 0.55, 3.0)], color, rough=0.25, coat=0.8)
    b.quad([F(1.0, -0.65, 0.8), F(1.0, 0.65, 0.8), F(1.55, 0.55, 3.0), F(1.55, -0.55, 3.0)][::-1], color, rough=0.25, coat=0.8)
    pod(b, F(-2.1, 0, 2.3), F(0.0, 0, 2.3), 0.38, (0.10, 0.055, 0.03), 6)
    b.bar(F(1.4, 0, 2.9), F(1.3, 0, 3.6), 0.13, GREY, 4)
    b.bar(F(1.2, -0.95, 3.65), F(1.2, 0.95, 3.65), 0.12, DARK, 4)
    b.ball(F(1.6, 0, 3.15), 0.32, n=6, **lit(n, (4, 3.2, 2.0), (0.85, 0.82, 0.70)))


def crate(b, x, y, turn, w, h, fill, z=0.0):
    F = spot(x, y, turn, z)
    for q in range(3):
        slab(b, F, -w / 2, w / 2, -w / 2, w / 2, h * (0.02 + 0.34 * q), h * (0.28 + 0.34 * q), V(WOOD) * (1.0 + 0.12 * q), top=q == 2, pattern=3)
    for i in range(9 if fill is not None else 0):
        b.ball(F((i % 3 - 1) * w * 0.29, (i // 3 - 1) * w * 0.29, h + 0.1), w * 0.17, V(fill) * b.rng.uniform(0.85, 1.15), 6, rough=0.4)


def cut(P, axis, at, side):
    """What is left of a polygon with only outer corners on one side of a line (side = 1: above it)"""
    out = []
    for p, q in zip(P, P[1:] + P[:1]):
        a, c = side * (p[axis] - at), side * (q[axis] - at)
        if a >= 0:
            out.append(p)
        if a * c < 0:
            t = a / (a - c)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def poster(b, S, w, h, kind, n, strips=1):
    """A bold picture of quads and discs, w x h cm. S(x, y, l) = a place on it: x to the right, y up, l = how far in front. strips: it bends around a column in so many flat parts. At night it is lit from behind"""
    def flat(P, col, l):
        P = [(float(x), float(y)) for x, y in P]
        if sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(P, P[1:] + P[:1])) < 0:
            P = P[::-1]
        for i in range(strips):
            Q = P
            for a, at, e in ((0, w * i / strips, 1), (0, w * (i + 1) / strips, -1), (1, 0, 1), (1, h, -1)):
                Q = cut(Q, a, at, e) if len(Q) > 2 else []
            if len(Q) > 2:
                R = V([S(x, y, 0.07 * l) for x, y in Q])
                o = V(S(w * (i + 0.5) / strips, h / 2, 1.0)) - V(S(w * (i + 0.5) / strips, h / 2, 0.0))
                b.add(R, np.tile(o, (len(R), 1)), [(0, k, k + 1) for k in range(1, len(R) - 1)], shade=1.0, **lit(n, V(col) * 1.5, col))

    def dot(x, y, r, col, l, parts=18):
        flat([(x + r * math.cos(t), y + r * math.sin(t)) for t in np.linspace(0, 2 * math.pi, parts, endpoint=False)], col, l)

    def ring(x, y, r, wide, col, l, parts=20):
        T = np.linspace(0, 2 * math.pi, parts + 1)
        for t, u in zip(T, T[1:]):
            flat([(x + q * math.cos(a), y + q * math.sin(a)) for q, a in ((r, t), (r, u), (r - wide, u), (r - wide, t))], col, l)

    def line(p, q, wide, col, l):
        p, q = V(p, float), V(q, float)
        e = V((q[1] - p[1], p[0] - q[0])) / np.hypot(*(q - p)) * wide / 2
        flat([p - e, q - e, q + e, p + e], col, l)

    m, g = w / 2, min(w, h)                                          # its middle, and the size of what it shows
    flat([(0, 0), (w, 0), (w, h), (0, h)], {"boat": (0.05, 0.36, 0.42), "bicycle": (0.80, 0.47, 0.07), "mountain": (0.60, 0.13, 0.05), "balloon": (0.06, 0.20, 0.42)}[kind], 0)
    if kind == "boat":
        X, Y = lambda x: m + x * g, lambda y: y * g
        dot(X(0.42), Y(0.62), 0.24 * g, (0.88, 0.62, 0.20), 1, 24)
        flat([(X(-0.03), Y(0.30)), (X(-0.03), Y(0.95)), (X(-0.46), Y(0.30))], (0.86, 0.80, 0.66), 3)     # two sails
        flat([(X(0.03), Y(0.30)), (X(0.36), Y(0.30)), (X(0.03), Y(0.84))], (0.78, 0.13, 0.04), 3)
        flat([(X(-0.03), Y(0.55)), (X(-0.03), Y(0.66)), (X(-0.223), Y(0.66)), (X(-0.296), Y(0.55))], (0.78, 0.13, 0.04), 4)
        line((X(0), Y(0.2)), (X(0), Y(0.97)), 0.03 * g, (0.16, 0.07, 0.03), 4)
        flat([(X(-0.50), Y(0.25)), (X(-0.34), Y(0.08)), (X(0.30), Y(0.08)), (X(0.48), Y(0.25))], (0.16, 0.07, 0.03), 5)
        flat([(X(-0.50), Y(0.25)), (X(-0.465), Y(0.21)), (X(0.44), Y(0.21)), (X(0.48), Y(0.25))], (0.86, 0.80, 0.66), 6)
        for k, (y, col) in enumerate(((0.045, (0.03, 0.16, 0.30)), (-0.045, (0.015, 0.07, 0.17)))):        # waves
            for i in range(int(w / (0.17 * g)) + 2):
                dot((i + 0.5 * k) * 0.17 * g, Y(y), 0.115 * g, col, 7 + k, 14)
    elif kind == "bicycle":
        dot(m, -0.95 * w, 1.10 * w, (0.10, 0.27, 0.10), 1, 60)             # a round hill
        k = min(w * 0.88, h * 1.5)
        X, Y, ink, red = lambda x: m + x * k, lambda y: 0.12 * h + y * k, (0.02, 0.035, 0.09), (0.66, 0.06, 0.03)
        for x in (-0.29, 0.29):
            dot(X(x), Y(0.17), 0.17 * k, (0.86, 0.80, 0.66), 2, 24)
            ring(X(x), Y(0.17), 0.185 * k, 0.034 * k, ink, 3, 24)
            for a in range(4):
                c, e = 0.16 * math.cos(a * math.pi / 4 + 0.2), 0.16 * math.sin(a * math.pi / 4 + 0.2)
                line((X(x - c), Y(0.17 - e)), (X(x + c), Y(0.17 + e)), 0.008 * k, ink, 3)
            dot(X(x), Y(0.17), 0.026 * k, ink, 4, 10)
        P = dict(r=(-0.29, 0.17), f=(0.29, 0.17), p=(-0.04, 0.16), s=(-0.12, 0.40), n=(0.20, 0.40), h=(0.175, 0.49))
        for a, c in ("rp", "rs", "ps", "sn", "pn", "nf"):
            line(*[(X(P[q][0]), Y(P[q][1])) for q in (a, c)], 0.032 * k, red, 5)
        line((X(0.20), Y(0.40)), (X(0.175), Y(0.49)), 0.03 * k, ink, 6)
        line((X(0.10), Y(0.505)), (X(0.26), Y(0.485)), 0.032 * k, ink, 6)
        line((X(-0.12), Y(0.40)), (X(-0.14), Y(0.46)), 0.03 * k, ink, 6)
        flat([(X(-0.22), Y(0.45)), (X(-0.07), Y(0.455)), (X(-0.07), Y(0.485)), (X(-0.22), Y(0.50))], ink, 6)
        dot(X(-0.04), Y(0.16), 0.045 * k, ink, 6, 14)
    elif kind == "mountain":
        dot(0.70 * w, 0.76 * h, 0.17 * g, (0.88, 0.62, 0.20), 1, 22)
        flat([(0.35 * w, 0), (1.3 * w, 0), (0.86 * w, 0.52 * h)], (0.05, 0.22, 0.30), 2)
        flat([(-0.35 * w, 0), (0.95 * w, 0), (0.36 * w, 0.82 * h)], (0.03, 0.07, 0.16), 3)
        flat([(0.36 * w, 0.82 * h), (0.36 * w, 0), (0.95 * w, 0)], (0.05, 0.13, 0.25), 4)                  # its side in the light
        flat([(0.36 * w, 0.82 * h), (0.184 * w, 0.615 * h), (0.27 * w, 0.54 * h), (0.36 * w, 0.62 * h)], (0.62, 0.66, 0.70), 5)
        flat([(0.36 * w, 0.82 * h), (0.36 * w, 0.62 * h), (0.43 * w, 0.52 * h), (0.5075 * w, 0.615 * h)], (0.88, 0.84, 0.74), 5)
        for i, x in enumerate((0.08, 0.26, 0.50, 0.72, 0.92)):                                             # firs
            t = (0.26, 0.19, 0.17, 0.22, 0.28)[i] * h
            flat([(x * w - 0.10 * w, 0), (x * w + 0.10 * w, 0), (x * w, t)], (0.02, 0.10, 0.05), 6 + i % 2)
    else:                                                          # a balloon that carries a basket
        for x, y, r in ((0.12, 0.24, 0.12), (0.27, 0.20, 0.10), (0.90, 0.60, 0.10), (0.78, 0.57, 0.08)):
            dot(x * w, y * h, r * w * 1.1, (0.80, 0.78, 0.70), 1, 14)
        x, y, r = m, 0.63 * h, 0.36 * min(w, h * 0.8)
        for q, col, l in ((1.0, (0.78, 0.13, 0.04), 3), (0.62, (0.88, 0.62, 0.20), 4), (0.24, (0.78, 0.13, 0.04), 5)):
            flat([(x + r * q * math.cos(t), y + r * math.sin(t)) for t in np.linspace(-0.45, math.pi + 0.45, 16)] + [(x - 0.20 * r * q, y - 1.35 * r), (x + 0.20 * r * q, y - 1.35 * r)], col, l)
        for e in (-1, 1):
            line((x + e * 0.17 * r, y - 1.35 * r), (x + e * 0.17 * r, y - 1.72 * r), 0.05 * r, (0.12, 0.05, 0.02), 3)
        flat([(x - 0.23 * r, y - 2.05 * r), (x + 0.23 * r, y - 2.05 * r), (x + 0.27 * r, y - 1.68 * r), (x - 0.27 * r, y - 1.68 * r)], (0.42, 0.20, 0.07), 4)


# ---- row 0: on the pavement next to the paper
def hydrant(b, n):
    patch(b, oval(5.4, 4.0, p=2, parts=16, wob=0.08), 0.12, (0.20, 0.20, 0.20))
    b.lathe((0, 0, 0.1), [(1.25, 0), (1.25, 0.35), (0.85, 0.45), (0.80, 2.7), (1.05, 2.8), (1.05, 3.05), (0.85, 3.2), (0.62, 3.8), (0.25, 4.05), (0.25, 4.4), (0, 4.45)], RED, 12, rough=0.35, coat=0.5)
    for a, r, l in ((-math.pi / 2, 0.52, 1.35), (0, 0.40, 1.25), (math.pi, 0.40, 1.25)):
        d = V((math.cos(a), math.sin(a), 0))
        b.bar(V((0, 0, 2.05)), d * l + (0, 0, 2.05), r, RED, 8, rough=0.35)
        b.bar(d * l + (0, 0, 2.05), d * (l + 0.25) + (0, 0, 2.05), r * 1.25, GOLD, 8, rough=0.3)
        disc(b, d * (l + 0.25) + (0, 0, 2.05), d, r * 1.25, GOLD, 8, rough=0.3)
    way(b, [(-1.4, -0.1, 1.9), (-1.2, -0.9, 1.2), (-0.4, -1.4, 1.1), (0, -1.5, 1.6)], 0.07, IRON, 3)


def post_box(b, n):
    F = spot()
    for u in (-1.2, 1.2):
        for d in (-0.9, 0.9):
            slab(b, F, u - 0.2, u + 0.2, d - 0.2, d + 0.2, 0, 1.2, IRON)
    slab(b, F, -1.6, 1.6, -1.25, 1.25, 1.0, 4.6, NAVY, rough=0.3, bottom=True)
    t = np.linspace(0, math.pi, 9)
    skin(b, [[(u, -1.25 * math.cos(q), 4.6 + 1.15 * math.sin(q)) for u in (-1.6, 1.6)] for q in t], NAVY, rough=0.3)
    for u in (-1.6, 1.6):
        b.add([(u, 0, 4.6)] + [(u, -1.25 * math.cos(q), 4.6 + 1.15 * math.sin(q)) for q in t], np.tile((np.sign(u), 0, 0.0), (10, 1)), [(0, i + 1, i + 2) for i in range(8)], NAVY, rough=0.3)
    slab(b, F, -1.1, 1.1, -1.45, -1.2, 4.1, 4.45, DARK)
    slab(b, F, -1.25, 1.25, -1.6, -1.2, 4.45, 4.65, GOLD, rough=0.3)
    b.quad([(-0.85, -1.3, 2.3), (0.85, -1.3, 2.3), (0.85, -1.3, 3.5), (-0.85, -1.3, 3.5)], CREAM)                # an envelope
    way(b, [(-0.8, -1.33, 3.45), (0, -1.33, 2.85), (0.8, -1.33, 3.45)], 0.06, RED, 3)


def tub(b, n):
    b.lathe((0, 0, 0), [(1.9, 0), (2.4, 2.3), (2.65, 2.3), (2.65, 2.85), (2.2, 2.85), (2.1, 2.5), (0, 2.6)], (0.44, 0.18, 0.09), 14, pattern=3)
    blooms(b, 0, 0, 4.7, 4.7, 2.7, (RED, GOLD, CREAM), 20, 0.82, 1.2)
    for i in range(6):
        a = i * 1.047
        pod(b, (0.3 * math.cos(a), 0.3 * math.sin(a), 3.0), (1.5 * math.cos(a), 1.5 * math.sin(a), 6.0 + (i % 3)), 0.34, GREENS[i % 4], 4, pattern=21)


def bench0(b, n):
    b.v.clear(), b.i.clear()
    b.n = 0
    C.bench(b, 0, 0, -math.pi / 2)
    F = spot()
    slab(b, F, 1.6, 3.6, -0.9, 0.6, 2.25, 2.4, CREAM)                 # a newspaper and a cup
    b.quad([F(1.8, -0.7, 2.44), F(2.5, -0.7, 2.44), F(2.5, 0.3, 2.44), F(1.8, 0.3, 2.44)], GREY)
    b.cylinder(F(-2.6, -0.2, 2.25), 0.26, 0.8, WHITE, 8, r2=0.34)
    b.cylinder(F(-2.6, -0.2, 2.62), 0.33, 0.22, ORANGE, 8)


def pigeons(b, n):
    for x, y, t, e in ((-3.2, 0.6, 0.3, True), (-0.6, -1.0, 2.6, False), (1.6, 1.1, 3.6, True), (3.4, -0.7, -0.9, False), (0.7, 2.6, 1.2, True)):
        pigeon(b, x, y, t, e, ((0.20, 0.23, 0.28), (0.50, 0.46, 0.40), (0.12, 0.14, 0.18))[int(x * 3) % 3])
    for i in range(14):
        a, q = i * 2.4, 0.45 * math.sqrt(i + 1)
        b.box((q * 1.6 * math.cos(a), q * math.sin(a), 0), (0.22, 0.18, 0.12), (0.80, 0.58, 0.26), a)


def bollards(b, n):
    P = [(-5.2, 0.5), (-1.8, -0.3), (1.8, -0.3), (5.2, 0.5)]
    for x, y in P:
        b.lathe((x, y, 0), [(0.75, 0), (0.7, 0.5), (0.45, 0.8), (0.42, 3.2), (0.62, 3.4), (0.62, 3.7), (0.35, 3.9)], IRON, 8, rough=0.35)
        b.ball((x, y, 4.25), 0.52, GOLD, 8, rough=0.3)
    for p, q in zip(P, P[1:]):
        t = np.linspace(0, 1, 8)
        dots = [(p[0] + (q[0] - p[0]) * s, p[1] + (q[1] - p[1]) * s, 3.3 - 5.2 * s * (1 - s)) for s in t]
        way(b, dots, 0.13, (0.20, 0.21, 0.22), 4, rough=0.35, metal=0.6)


def road_works(b, n):
    F = spot(0, 0, 0.12)
    for z in (1.6, 3.5):
        paint(b, [F(-4, -0.2, z), F(4, -0.2, z), F(4, -0.2, z + 1.4), F(-4, -0.2, z + 1.4)], V(ORANGE), (0, 6), (0, 1), id=6)
        paint(b, [F(4, 0.14, z), F(-4, 0.14, z), F(-4, 0.14, z + 1.4), F(4, 0.14, z + 1.4)], V(ORANGE), (0, 6), (0, 1), id=6)
        slab(b, F, -4, 4, -0.18, 0.1, z, z + 1.4, CREAM, bottom=True)
    for u in (-3.4, 3.4):
        for d in (-1.3, 1.3):
            b.bar(F(u, d, 0), F(u, 0, 5), 0.2, IRON, 4)
        b.cylinder(F(u, 0, 5), 0.3, 0.3, DARK, 6)
        b.ball(F(u, 0, 5.75), 0.55, n=8, **lit(n, (5, 2.2, 0.3), ORANGE))
    for x, y in ((5.4, -1.6), (-5.3, -1.0)):                           # cones
        b.box((x, y, 0), (1.7, 1.7, 0.22), DARK)
        b.lathe((x, y, 0.2), [(0.62, 0), (0.45, 1.0)], ORANGE, 10)
        b.lathe((x, y, 1.2), [(0.45, 0), (0.34, 0.7)], WHITE, 10)
        b.lathe((x, y, 1.9), [(0.34, 0), (0.16, 1.0), (0, 1.02)], ORANGE, 10)
    for i in range(5):                                               # stones that were taken out
        b.box((-1.2 + 1.1 * i, 1.7 + 0.3 * (i % 2), 0), (1.0, 0.8, 0.6), V((0.34, 0.33, 0.31)) * (0.8 + 0.1 * i), 0.5 * i, pattern=3)
    return [(0, -2, 9, (0.55, 0.26, 0.05))]


def crates(b, n):
    crate(b, -2.4, 0.4, 0.15, 3.4, 2.2, (0.78, 0.30, 0.02))
    crate(b, 1.6, 0.6, -0.1, 3.6, 2.0, None)
    crate(b, 1.4, 0.6, 0.12, 3.2, 1.9, (0.60, 0.04, 0.02), 2.0)
    crate(b, 0.0, -2.9, 0.5, 2.6, 1.5, None)
    b.ball((0.0, -2.9, 1.5), 1.05, (0.22, 0.42, 0.05), 10, squash=0.7, bumps=0.1)
    b.ball((3.6, -2.3, 0.42), 0.42, (0.78, 0.30, 0.02), 6)


def meters(b, n):
    for x, e in ((-1.0, 0), (1.0, 0.1)):
        way(b, [(0, 0, 0), (0, 0, 3.6), (x, 0, 4.4)], 0.26, (0.30, 0.31, 0.32), 6, rough=0.35)
        b.lathe((x, 0, 4.3), [(0.35, 0), (0.75, 0.4), (0.85, 1.5), (0.8, 2.0), (0.45, 2.5), (0, 2.65)], (0.10, 0.28, 0.30), 10, squash=0.7, rough=0.3)
        disc(b, (x, -0.62, 6.0), (0, -1, 0.0), 0.52, CREAM, 10)
        b.bar((x, -0.66, 6.0), (x + 0.3, -0.66, 6.3), 0.07, RED, 3)
        slab(b, spot(), x - 0.12, x + 0.12, -0.66, -0.5, 4.8, 5.2, GOLD)
    b.cylinder((0, 0, 0), 0.8, 0.25, IRON, 8)


def small_lamp(b, n):
    lamp(b, 0, 0, 8.8, n)
    b.lathe((0, 0, 0), [(1.4, 0), (1.3, 0.7), (0.5, 1.0)], V(PAVE), 8)
    b.lathe((0, 0, 5.4), [(0.3, 0), (0.95, 0.5), (1.0, 0.9), (0, 1.0)], (0.30, 0.17, 0.07), 8)
    for i in range(7):
        a = i * 0.9
        b.ball((0.8 * math.cos(a), 0.8 * math.sin(a), 6.35 - 0.25 * (i % 2)), 0.5, (RED, GREENS[1], GOLD)[i % 3], 6, pattern=21)
    return [(0, 0, 17, V(WARM) * 0.85)]


def menu_board(b, n):
    F = spot(0, 0, 0.1)
    for e in (-1, 1):
        P = [F(-1.7 * -e, e * 1.3, 0.2), F(1.7 * -e, e * 1.3, 0.2), F(1.7 * -e, e * 0.1, 4.8), F(-1.7 * -e, e * 0.1, 4.8)]
        b.quad(P, (0.035, 0.05, 0.045), rough=0.8, shade=0.9)
        for k in range(4):
            way(b, [P[k], P[(k + 1) % 4]], 0.2, WOOD, 4)
    q = lambda u, z: F(u, -1.3 + 1.2 * (z - 0.2) / 4.6 - 0.12, z)
    way(b, [q(-0.6, 3.9), q(-0.5, 3.0), q(0.5, 3.0), q(0.6, 3.9), q(-0.6, 3.9)], 0.07, WHITE, 3)                  # a cup in chalk
    way(b, [q(0.58, 3.6), q(0.95, 3.5), q(0.55, 3.15)], 0.07, WHITE, 3)
    for z, l in ((2.4, 1.1), (1.8, 0.8), (1.2, 1.0)):
        b.bar(q(-1.1, z), q(-1.1 + l, z), 0.07, (GOLD, WHITE, TEAL)[int(z * 2) % 3], 3)
        b.bar(q(0.7, z), q(1.1, z), 0.07, WHITE, 3)
    b.lathe((3.1, 0.3, 0), [(0.8, 0), (1.0, 1.4), (1.1, 1.4), (0, 1.3)], TEAL, 8)
    blooms(b, 3.1, 0.3, 2.3, 2.3, 1.4, (GOLD, WHITE), 9, 0.5, 1.0)


def bin_(b, n):
    b.lathe((0, 0, 0), [(1.25, 0), (1.45, 0.3), (1.45, 4.0), (1.6, 4.1), (1.6, 4.4), (1.1, 4.5), (0.9, 4.0)], (0.05, 0.20, 0.12), 14, rough=0.5)
    for i in range(12):
        a = i * math.pi / 6
        b.bar((1.48 * math.cos(a), 1.48 * math.sin(a), 0.4), (1.48 * math.cos(a), 1.48 * math.sin(a), 3.9), 0.1, (0.09, 0.32, 0.19), 3)
    for i, (x, y, c) in enumerate(((0.3, -0.2, CREAM), (-0.5, 0.2, ORANGE), (0.2, 0.6, (0.3, 0.6, 0.6)))):
        b.box((x, y, 4.0), (0.8, 0.5, 1.0), c, i * 1.2, taper=0.7)
    b.ball((2.6, -1.0, 0.35), 0.38, CREAM, 6, bumps=0.4)


def news_box(b, n):
    F = spot(0, 0, -0.1)
    for u, col in ((-1.75, RED), (1.75, GOLD)):
        slab(b, F, u - 1.0, u + 1.0, -0.8, 0.8, 0, 0.5, DARK)
        slab(b, F, u - 0.25, u + 0.25, -0.3, 0.3, 0.5, 1.6, DARK)
        slab(b, F, u - 1.45, u + 1.45, -1.1, 1.1, 1.5, 5.2, col, rough=0.3, bottom=True)
        slab(b, F, u - 1.45, u + 1.45, -0.6, 1.1, 5.2, 5.9, V(col) * 0.8, rough=0.3)
        slab(b, F, u - 1.1, u + 1.1, -1.2, -1.0, 2.7, 4.9, CREAM)
        for z, l in ((4.4, 0.95), (3.4, 0.4), (3.0, 0.6)):
            slab(b, F, u - 0.95, u - 0.95 + 2 * l, -1.26, -1.2, z, z + 0.24 + 0.1 * (z > 4), DARK)
        slab(b, F, u + 0.05, u + 0.95, -1.27, -1.2, 3.0, 4.1, TEAL)
        slab(b, F, u - 1.0, u + 1.0, 1.1, 1.18, 2.2, 4.6, CREAM)            # its back, for a box that stands turned
        slab(b, F, u - 0.7, u + 0.7, 1.18, 1.24, 2.6, 4.2, NAVY)


def play_things(b, n):
    F = spot(0, 0, 0.35)
    P = [[F(u, d, 0.95 + (0.5 * (abs(u) - 2.2) if abs(u) > 2.2 else 0)) for u in (-3.3, -2.7, -2.2, 0, 2.2, 2.7, 3.3)] for d in (-0.85, 0.85)]
    skin(b, P, ORANGE, rough=0.6)
    skin(b, [[V(q) - (0, 0, 0.16) for q in r] for r in P[::-1]], WOOD)
    way(b, [V(q) - (0, 0, 0.07) for q in P[0]], 0.1, WOOD, 4)
    for u in (-1.7, 1.7):
        b.bar(F(u, -0.8, 0.4), F(u, 0.8, 0.4), 0.12, GREY, 4)
        for d in (-0.75, 0.75):
            b.bar(F(u, d - 0.2, 0.4), F(u, d + 0.2, 0.4), 0.4, CREAM, 8)
            disc(b, F(u, d - 0.21, 0.4), V(F(0, -1, 0)) - V(F(0, 0, 0)), 0.4, CREAM, 8)
    b.ball((3.4, 1.8, 1.0), 1.0, (0.75, 0.27, 0.03), 12, rough=0.6)
    for u, w in (((1, 0, 0), (0, 0, 1)), ((0, 1, 0), (0, 0, 1)), ((1, 0, 0), (0, 1, 0))):
        way(b, bow((3.4, 1.8, 1.0), u, w, 1.0, parts=12), 0.05, DARK, 3)


def suitcase(b, n):
    F = spot(0, 0, -0.2)
    slab(b, F, -1.9, 1.9, -0.7, 0.7, 0.3, 4.0, TEAL, rough=0.4, bottom=True)
    for u in (-1.1, 1.1):
        slab(b, F, u - 0.2, u + 0.2, -0.8, 0.8, 0.25, 4.1, (0.32, 0.15, 0.05), bottom=True)
        slab(b, F, u - 0.28, u + 0.28, -0.9, -0.78, 2.9, 3.4, GOLD, rough=0.3)
    way(b, [F(-0.6, 0, 4.0), F(-0.6, 0, 5.4), F(0.6, 0, 5.4), F(0.6, 0, 4.0)], 0.13, GREY, 4, metal=0.6)
    for u, d in ((-1.5, -0.4), (1.5, -0.4), (-1.5, 0.4), (1.5, 0.4)):
        b.ball(F(u, d, 0.2), 0.22, DARK, 6)
    G = spot(3.6, 0.6, 0.3)
    slab(b, G, -1.3, 1.3, -0.6, 0.6, 0, 1.8, (0.42, 0.21, 0.08), rough=0.6)
    way(b, bow(G(0, 0, 1.8), V(G(1, 0, 0)) - V(G(0, 0, 0)), (0, 0, 1), 0.6, 0, math.pi, 6), 0.11, DARK, 4)
    b.lathe(G(0, 0, 1.8), [(0.95, 0), (0.95, 0.1), (0.55, 0.15), (0.5, 0.75), (0, 0.85)], CREAM, 12)


def trough(b, n):
    F = spot()
    slab(b, F, -5.2, 5.2, -1.2, 1.2, 0.3, 2.3, V(PAVE) * 0.9, pattern=41, id=13)
    slab(b, F, -5.5, 5.5, -1.5, 1.5, 2.1, 2.5, PAVE, bottom=True)
    for u in (-4, 4):
        slab(b, F, u - 0.6, u + 0.6, -1, 1, 0, 0.35, DARK)
    for u, c in ((-3.4, (RED, CREAM)), (0, (GOLD, ORANGE)), (3.4, (CREAM, RED))):
        blooms(b, u, 0, 3.5, 2.7, 2.3, c, 6, 0.68, 1.1)
    for u in (-5.0, -1.7, 1.7, 5.0):
        b.ball((u, 0, 3.5), 0.9, GREENS[1], 8, squash=1.15, bumps=0.08, pattern=21)


# ---- row 1: small scenes, 27 to 74 cm from the paper
def park_corner(b, n):
    patch(b, oval(41, 21.6, p=3.4, wob=0.035), 0.45, LAWN, PAVE, pattern=21)
    t = np.linspace(-1, 1, 11)
    b.ribbon([(18.7 * s, -3.5 + 4.5 * math.sin(s * 2.0)) for s in t], 4.6, SANDY, 0.62, pattern=3, shade=1.0, rough=0.9)
    tree(b, -11, 4.4, 22, GREENS[1], "low", 0.4, 6 if n else 0)
    tree(b, 13, 7.5, 15, (0.36, 0.30, 0.03), "round", 0.4)
    C.bench(b, 3, 4.6, -math.pi / 2)
    person(b, 1.2, 4.2, 1.2, ORANGE, -math.pi / 2, 4.4)
    person(b, -5.5, -5.2, 0.6, TEAL, 0.3, 5.0)
    flowers(b, 11.5, -7, 9, 4, 0.5, (RED, GOLD, CREAM), 12, 0.75)
    hedge(b, 2, 18, 9.4, 11, 2.6, 0.3)
    lamp(b, 17.3, 3.4, 13, n)
    return [(17.3, 0, 24, WARM), (-8, 0, 16, V(WARM) * 0.5)]


def little_fountain(b, n):
    patch(b, oval(25, 25, p=2, parts=20), 0.35, PAVE, SAND, pattern=41, id=13)
    C.fountain(b, 0, 0, 0.40, False)
    for a in range(3 if n else 0):
        b.ball((6.8 * math.cos(a * 2.09 + 0.5), 6.8 * math.sin(a * 2.09 + 0.5), 4.0), 0.6, (4.5, 3.2, 1.6), 4, pattern=255)
    for a in (0.5, 2.64):
        flowers(b, 15.5 * math.cos(a), 6 * math.sin(a) + 2, 5, 5, 0.3, (GOLD, RED), 3, 0.9)
    person(b, -10.6, -3.5, 0.4, RED, 0.9, 4.9)
    person(b, 9.6, -5.5, 0.4, GOLD, 2.4, 3.6)
    return [(0, 0, 21, (0.85, 0.60, 0.33))]


def food_truck(b, n):
    F = spot(-4, 3)
    slab(b, F, -9.5, 9.5, -4, 4, 1.6, 11.2, TEAL, rough=0.3, bottom=True, coat=0.6)
    slab(b, F, -9.7, 9.7, -4.15, 4.15, 1.4, 2.6, CREAM, rough=0.4)
    slab(b, F, -9.8, 9.8, -4.3, 4.3, 11.2, 11.8, CREAM, rough=0.4, bottom=True)
    slab(b, F, 9.5, 13.2, -3.8, 3.8, 1.6, 5.6, TEAL, rough=0.3, coat=0.6)      # the nose
    b.quad([F(9.55, -3.6, 9.8), F(12.4, -3.6, 5.6), F(12.4, 3.6, 5.6), F(9.55, 3.6, 9.8)], DARK, rough=0.08, coat=1.0)
    for d in (-3.6, 3.6):
        b.add([F(9.5, d, 5.6), F(12.4, d, 5.6), F(9.5, d, 9.8)], np.tile(V(F(0, d, 0)) - V(F(0, 0, 0)), (3, 1)), [(0, 1, 2)], DARK, rough=0.1, coat=1.0)
    for u in (-6.2, 9.0):
        wheel(b, F, u, -4.2, 1.6)
        wheel(b, F, u, 4.2, 1.6, 1)
    for d in (-2.6, 2.6):
        b.ball(F(13.2, d, 3.8), 0.65, n=8, **lit(n, (4, 3.3, 2.1), CREAM))
    slab(b, F, -7.4, 3.2, -4.2, -3.9, 5.2, 9.8, **lit(n, (1.7, 1.0, 0.42), (0.20, 0.11, 0.05)))          # the counter: light inside, a cook
    person(b, *F(-3.5, -4.0, 4.1), WHITE, -math.pi / 2, 5.0)
    slab(b, F, -7.8, 3.6, -5.6, -4.0, 4.7, 5.2, CREAM, bottom=True)
    for u, c in ((-6.5, RED), (-5.8, GOLD), (1.6, ORANGE)):
        b.cylinder(F(u, -5, 5.2), 0.28, 1.0, c, 6)
    paint(b, [F(-7.8, -8.2, 9.0), F(3.6, -8.2, 9.0), F(3.6, -4.1, 10.8), F(-7.8, -4.1, 10.8)], RED, (0, 6), (0, 1), id=6, shade=1.0)
    paint(b, [F(-7.8, -8.2, 8.0), F(3.6, -8.2, 8.0), F(3.6, -8.2, 9.0), F(-7.8, -8.2, 9.0)], RED, (0, 6), (0, 1), id=6)
    picture(b, F, 5, 8.6, 5.6, 9.4, 64 + 0, V(ORANGE) * 0.9, -4.3)
    b.cone(F(-3, 0, 15.6), 1.5, -3.8, (0.62, 0.36, 0.12), 10)          # a big ice cream on the roof
    for i, (u, z, c) in enumerate(((-3.9, 16.0, CREAM), (-2.1, 16.0, (0.62, 0.20, 0.08)), (-3, 17.4, CREAM))):
        b.ball(F(u, 0, z), 1.35, c, 10, rough=0.4)
    for x, y, c in ((-14.5, -5.5, RED), (12.5, -7.0, GOLD)):
        table(b, x, y, chairs=2, turn=0.4)
        parasol(b, x, y, 7.6, 4.3, c, CREAM)
    person(b, 0.5, -5.6, 0, NAVY, math.pi / 2, 5.2)
    person(b, 3.2, -6.2, 0, ORANGE, 1.9, 4.8)
    C.globes(b, F(9.4, -4, 11.6), (12.5, -7, 9.2), 0.8, n, 3.0, 0.4)
    return [(-5, -7, 21, V(WARM) * 1.1), (11, -7, 12, V(WARM) * 0.5)]


def flower_stall(b, n):
    F = spot()
    for row in range(3):                                             # steps with buckets
        slab(b, F, -10, 10, -4 + 2.8 * row, -1.2 + 2.8 * row, 0, 1.0 + 1.7 * row, V(WOOD) * (0.8 + 0.1 * row), pattern=3)
        for i in range(5):
            u, d, z = -8.0 + 4.0 * i, -2.6 + 2.8 * row, 1.0 + 1.7 * row
            b.cylinder(F(u, d, z), 0.75, 1.4, (0.42, 0.44, 0.45), 7, r2=1.0, metal=0.5, rough=0.4)
            c = (RED, GOLD, CREAM, ORANGE, (0.70, 0.16, 0.10), (0.85, 0.62, 0.10))[(i * 2 + row) % 6]
            b.ball(F(u, d, z + 2.0), 1.15, GREENS[i % 4], 6, bumps=0.2, pattern=21)
            for a in (0.4, 2.5, 4.6):
                b.ball(F(u + 0.65 * math.cos(a), d + 0.65 * math.sin(a), z + 2.9), 0.68, V(c) * b.rng.uniform(0.85, 1.1), 4, pattern=21)
    for u in (-10.6, 10.6):
        for d, h in ((-5.4, 11.5), (4.8, 15)):
            b.bar(F(u, d, 0), F(u, d, h), 0.32, WHITE, 5)
    for a, c, z in ((-7.6, -1.2, (10.4, 14.4)), (-1.2, 5.4, (14.4, 15.4))):
        P = [F(-11.4, a, z[0]), F(11.4, a, z[0]), F(11.4, c, z[1]), F(-11.4, c, z[1])]
        paint(b, P, (0.05, 0.28, 0.13), (0, 8), (0, 1), id=6, shade=1.0)
    paint(b, [F(-11.4, -7.6, 9.0), F(11.4, -7.6, 9.0), F(11.4, -7.6, 10.4), F(-11.4, -7.6, 10.4)], (0.05, 0.28, 0.13), (0, 8), (0, 1), id=6)
    picture(b, F, -2, 2, 14.6, 18.6, 67, (0.05, 0.28, 0.13), -1.6)
    slab(b, F, -2.1, 2.1, -1.5, -1.2, 14.4, 18.7, WOOD)
    person(b, 13.6, -3.0, 0, (0.05, 0.28, 0.13), -2.6, 5.4)
    pod(b, (12.6, -4.2, 2.3), (12.2, -4.8, 4.6), 0.7, RED, 6, pattern=21)
    person(b, -13.4, -4.4, 0, GOLD, 0.5, 5.0)
    b.ball(F(0, -4.2, 9.6), 0.8, n=8, **lit(n, (6, 3.9, 1.6), CREAM))
    return [(0, -6, 21, WARM)]


def parked_cars(b, n):
    patch(b, oval(44, 13, 0, 5.5, p=8, parts=24), 0.55, PAVE, V(PAVE) * 1.15, pattern=41, id=13)
    b.toy_car((-13.5, -5.0, 0), 0.05, RED)
    b.toy_car((-3.2, -4.8, 0), -0.04, CREAM)
    C.taxi(b, 8.5, -5.0, 0.03, n)
    b.toy_car((18.2, -4.9, 0), 0.02, NAVY)
    for x in (-19, 2.6):
        b.cylinder((x, 5, 0.4), 2.2, 0.35, (0.10, 0.07, 0.05), 8)
    tree(b, -19, 5, 19, GREENS[0], "tall", 0.5)
    tree(b, 2.6, 5, 16, (0.55, 0.22, 0.02), "round", 0.5)
    lamp(b, 13, 2.5, 17, n, 2)
    person(b, -8, 1.8, 0.6, TEAL, -1.2, 5.2)
    return [(13, -1, 24, WARM)]


def scooters(b, n):
    patch(b, oval(27, 13, p=7, parts=28), 0.3, V(PAVE) * 0.95, V(PAVE) * 1.15, pattern=41, id=13)
    for i, c in enumerate((GOLD, TEAL, RED)):
        scooter(b, -9.0 + 4.4 * i, -1.5, 1.9 + 0.08 * i, c, n)
    for i, c in enumerate((NAVY, ORANGE, CREAM)):
        x = 5.0 + 3.0 * i
        way(b, [(x, -2.6, 0.2), (x, -2.6, 2.2), (x, 1.0, 2.2), (x, 1.0, 0.2)], 0.16, GREY, 5, metal=0.6, rough=0.35)
        bike(b, x + 0.5, -0.8, 1.66, c)
    b.bar((-0.6, 4.4, 0), (-0.6, 4.4, 11), 0.25, GREY, 5)
    slab(b, spot(), -2.7, 1.5, 4.1, 4.3, 7.2, 11.2, NAVY, bottom=True)
    slab(b, spot(), -2.4, 1.2, 4.0, 4.1, 7.5, 10.9, CREAM)
    way(b, bow((-1.5, 3.9, 8.6), (1, 0, 0), (0, 0, 1), 0.62, parts=8), 0.1, NAVY, 3)
    way(b, bow((0.3, 3.9, 8.6), (1, 0, 0), (0, 0, 1), 0.62, parts=8), 0.1, NAVY, 3)
    way(b, [(-1.5, 3.9, 8.6), (-1.1, 3.9, 9.7), (-0.1, 3.9, 9.7), (0.3, 3.9, 8.6)], 0.1, NAVY, 3)
    person(b, -12.0, 2.6, 0.3, RED, -0.8, 5.2)
    return [(0, -2, 15, V(WARM) * 0.45)]


def bus_stop(b, n):
    F = spot(-2, 3)
    patch(b, oval(37, 14, 0, 1, p=8, parts=28), 0.4, V(PAVE) * 1.05, V(PAVE) * 0.8, pattern=41, id=13)
    for u in (-9, 0, 9):
        b.bar(F(u, 3, 0.3), F(u, 3, 10), 0.32, TEAL, 5)
        b.bar(F(u, 3, 9.4), F(u, -3.6, 11), 0.28, TEAL, 5)
    P = [[F(u, d, z) for u in np.linspace(-10.5, 10.5, 8)] for d, z in ((-4.4, 11.6), (-2, 11.0), (1, 10.4), (4, 10.4))]
    skin(b, P, ORANGE, rough=0.35)
    slab(b, F, -10.5, 10.5, -4.5, -4.2, 11.0, 11.9, CREAM, bottom=True)
    for u0, u1 in ((-8.8, -0.3), (0.3, 8.8)):                        # panes at the back
        b.quad([F(u0, 3, 1.4), F(u1, 3, 1.4), F(u1, 3, 8.8), F(u0, 3, 8.8)], (0.16, 0.30, 0.32), rough=0.06, coat=1.0)
        slab(b, F, u0, u1, 2.9, 3.1, 8.8, 9.2, TEAL)
    slab(b, F, 9.0, 9.6, -2.6, 2.6, 1.4, 9.4, IRON)                   # a picture at its end
    paint(b, [F(8.9, 2.3, 1.8), F(8.9, -2.3, 1.8), F(8.9, -2.3, 9.0), F(8.9, 2.3, 9.0)], (0, 0, 0), (0.15, 0.85), (0, 1), id=2)
    slab(b, F, -8, 1, 1.0, 2.4, 1.9, 2.2, WOOD, bottom=True)
    for u in (-7, 0):
        b.bar(F(u, 1.7, 0.3), F(u, 1.7, 2.0), 0.2, IRON, 4)
    if n:
        slab(b, F, -8, 8, -0.4, 0.4, 10.3, 10.5, (5, 4, 2.6), bottom=True, pattern=255)
    person(b, *F(-5.5, 1.4, 1.2), RED, -math.pi / 2, 4.6)
    person(b, *F(4.5, -1.5, 0.4), NAVY, -1.4, 5.4)
    person(b, *F(6.6, -0.8, 0.4), GOLD, -1.8, 4.9)
    b.bar((14, -2.2, 0), (14, -2.2, 13), 0.25, IRON, 5)
    disc(b, (14, -2.6, 13.4), (0, -1, 0), 2.1, NAVY, 16)
    disc(b, (14, -2.0, 13.4), (0, 1, 0), 2.1, NAVY, 16)
    slab(b, spot(), 12.8, 15.2, -2.75, -2.65, 12.6, 14.4, CREAM)      # a bus without letters
    slab(b, spot(), 13.0, 15.0, -2.85, -2.75, 13.5, 14.2, NAVY)
    for x in (13.4, 14.6):
        disc(b, (x, -2.8, 12.5), (0, -1, 0), 0.34, CREAM, 8)
    slab(b, spot(), 13.1, 14.9, -2.6, -2.4, 6.5, 9.5, CREAM)
    return [(-2, -1, 20, (0.95, 0.72, 0.44))]


def news_kiosk(b, n):
    patch(b, oval(24, 20, 0, 0, p=2.6, parts=26), 0.3, PAVE, V(PAVE) * 0.8, pattern=41, id=13)
    G = (0.035, 0.19, 0.12)
    b.cylinder((0, 1, 0), 6.2, 1.0, IRON, 8)
    C.rounded(b, 0, 1, 5.6, 1.0, 10.5, C.SHOP, G, 6, 8, (4.3, 9.5))
    a = np.linspace(0, 2 * math.pi, 9)
    for i in range(8):                                               # a roof like an umbrella
        f = lambda t, r, z: (r * math.cos(t), 1 + r * math.sin(t), z)
        paint(b, [f(a[i], 8.6, 9.4), f(a[i + 1], 8.6, 9.4), f(a[i + 1], 5.0, 12.2), f(a[i], 5.0, 12.2)], GOLD, (0, 2), (0, 1), id=6, shade=1.0)
    b.lathe((0, 1, 12.0), [(5.2, 0), (5.2, 0.8), (3.8, 2.8), (2.9, 4.6), (1.1, 6.2), (0.5, 7.0), (0.3, 9)], COPPER, 8, smooth=False, rough=0.5)
    b.ball((0, 1, 21.2), 0.6, GOLD, 6, rough=0.3)
    F = spot(0, -6.0)
    slab(b, F, -4.4, 4.4, -1.5, 0.6, 0.2, 3.0, G, pattern=3)          # papers and magazines
    for i in range(5):
        u = -3.5 + 1.75 * i
        b.quad([F(u - 0.75, -1.4, 3.1), F(u + 0.75, -1.4, 3.1), F(u + 0.75, 0.5, 4.3), F(u - 0.75, 0.5, 4.3)], (CREAM, RED, GOLD, TEAL, ORANGE)[i], rough=0.5)
        b.quad([F(u - 0.5, -1.05, 3.4), F(u + 0.5, -1.05, 3.4), F(u + 0.5, -0.3, 3.88), F(u - 0.5, -0.3, 3.88)], (NAVY, CREAM, DARK, CREAM, NAVY)[i], rough=0.5)
    person(b, 8.0, -4.6, 0.3, ORANGE, 2.6, 5.2)
    slab(b, spot(8.0, -4.6, 2.6 + math.pi / 2), -1.0, 1.0, -1.35, -1.25, 3.0, 4.6, CREAM)
    person(b, -9.4, -2.0, 0.3, NAVY, 0.4, 5.0)
    if n:
        for q in range(8):
            b.ball((7.7 * math.cos(a[q]), 1 + 7.7 * math.sin(a[q]), 9.3), 0.42, (5, 3.2, 1.3), 4, pattern=255)
    return [(0, -6, 20, WARM)]


def rider(b, n):
    """A rider of bronze on a high base"""
    patch(b, oval(22, 21, p=2.4, parts=28), 0.45, LAWN, PAVE, pattern=21)
    F, M, k = spot(0, 0.5), (0.13, 0.20, 0.13), dict(rough=0.45, metal=0.5)
    slab(b, F, -6.2, 6.2, -4.2, 4.2, 0.2, 1.4, PAVE, pattern=3)
    slab(b, F, -5.2, 5.2, -3.2, 3.2, 1.4, 2.5, PAVE, pattern=3)
    slab(b, F, -4.3, 4.3, -2.3, 2.3, 2.5, 8.6, CREAM, pattern=3)
    slab(b, F, -4.9, 4.9, -2.9, 2.9, 8.6, 9.6, PAVE, bottom=True)
    slab(b, F, -2.4, 2.4, -2.45, -2.3, 4.2, 6.9, GOLD, rough=0.35)
    slab(b, F, -2.0, 2.0, -2.55, -2.45, 4.6, 6.5, M, rough=0.4)
    P = lambda u, z, d=0.0: F(u, d, 9.6 + z)
    pod(b, P(-2.9, 3.4), P(2.5, 5.2), 1.35, M, 10, **k)
    pod(b, P(1.5, 4.7), P(3.6, 8.3), 0.8, M, 8, **k)
    pod(b, P(2.9, 8.2), P(5.0, 7.0), 0.55, M, 6, **k)
    for e in (-0.7, 0.7):
        way(b, [P(-2.0, 3.6, e), P(-1.7, 1.9, e), P(-2.5, 1.1, e), P(-2.2, 0, e)], 0.36, M, 5, **k)
        way(b, [P(1.7, 4.4, e), P(3.6, 4.0 - e, e), P(3.3, 2.5 - e, e)], 0.32, M, 5, **k)
        pod(b, P(-0.1, 5.6, e * 1.3), P(0.7, 3.0, e * 1.9), 0.42, M, 5, **k)
    way(b, [P(-2.7, 4.1), P(-3.9, 3.9), P(-4.3, 2.2)], 0.4, M, 5, **k)
    pod(b, P(-0.5, 5.2), P(0.0, 8.8), 0.85, M, 8, **k)
    b.ball(P(0.1, 9.4), 0.62, M, 8, **k)
    b.bar(P(0, 8.2, 0.6), P(1.7, 10.4, 0.8), 0.27, M, 5, **k)
    b.ball(P(1.9, 10.9, 0.8), 0.55, GOLD, 8, rough=0.25)
    pod(b, P(-0.3, 8.4, 0), P(-2.6, 5.4, 0.2), 0.7, V(M) * 0.8, 6, **k)
    for x, y, c in ((-7.2, -5.2, (RED, GOLD)), (7.2, -5.2, (GOLD, CREAM))):
        flowers(b, x, y, 5, 4, 0.45, c, 8, 0.65)
    person(b, 1.6, -8.4, 0.5, TEAL, math.pi / 2, 5.0)
    if n:
        for x in (-5, 5):
            b.ball((x, -5.6, 0.9), 0.5, (6, 4.4, 2.2), 6, pattern=255)
    return [(0, -5, 18, V(WARM) * 0.9)]


def dog_walk(b, n):
    b.lathe((-6, 2, 0), [(4.2, 0), (4.7, 2.6), (5.0, 2.6), (5.0, 3.3), (4.3, 3.3), (4.2, 2.8), (0, 2.9)], TEAL, 16, rough=0.6)
    tree(b, -6, 2, 21, GREENS[3], "ball", 2.6)
    for i in range(8):
        a = i * 0.785
        b.ball((-6 + 3.4 * math.cos(a), 2 + 3.4 * math.sin(a), 3.3), 0.9, (CREAM, RED, GREENS[0])[i % 3], 6, pattern=21, bumps=0.2)
    person(b, 4.5, -2, 0, RED, 0.1, 5.6)
    for x, y, c, s, t in ((9.4, -3.2, (0.45, 0.24, 0.08), 1.15, 0.1), (11.2, -0.6, (0.60, 0.56, 0.48), 0.8, -0.2), (8.2, 1.4, (0.06, 0.05, 0.05), 1.0, 0.25)):
        dog(b, x, y, t, c, s)
        way(b, [(5.1, -2, 2.5), ((5.1 + x) / 2, (y - 2) / 2, 1.9), (x + 0.6, y, 2.0 * s)], 0.06, DARK, 3)
    person(b, -0.6, 3.2, 0, NAVY, -0.4, 5.2)
    person(b, 0.9, 2.6, 0, GOLD, -0.6, 3.6)
    return [(-3, -2, 14, V(WARM) * 0.45)]


def lamp_and_bench(b, n):
    patch(b, oval(33, 13, p=6, parts=28), 0.25, V((0.40, 0.17, 0.09)), PAVE, pattern=41, id=13)
    lamp(b, 0, 1, 23, n, 2)
    for e in (-1, 1):
        C.bench(b, e * 8.5, 1.5, -math.pi / 2)
        b.lathe((e * 1.9, 1, 13.6), [(0.3, 0), (1.5, 0.8), (1.6, 1.4), (0, 1.5)], (0.28, 0.16, 0.06), 8)
        b.bar((e * 1.9, 1, 15), (0, 1, 17.6), 0.09, IRON, 3)
        flowers(b, e * 1.9, 1, 3.2, 3.2, 15.0, (RED, GOLD, CREAM), 7, 0.6)
    person(b, -9.6, 0.9, 1.0, TEAL, -math.pi / 2, 4.6)
    person(b, -7.4, 0.9, 1.0, CREAM, -math.pi / 2, 4.4)
    person(b, 13.8, -2.4, 0.2, ORANGE, 2.7, 5.2)
    b.lathe((8.0, -0.2, 0.2), [(0.7, 0), (0.6, 1.3)], (0.40, 0.20, 0.08), 6)
    pigeon(b, 3.6, -3.6, 0.6, True)
    pigeon(b, -3.0, -4.2, 2.4)
    return [(0, -2, 28, V(WARM) * 1.1)]


def fruit_stall(b, n):
    C.stall(b, 0, 0, -math.pi / 2, RED, n, 1)
    person(b, 4.5, -9.2, 0, TEAL, math.pi / 2 + 0.3, 5.4)
    crate(b, 12.4, -1.5, 0.2, 3.6, 2.4, (0.76, 0.58, 0.06))
    crate(b, 12.0, 3.0, -0.1, 3.6, 2.4, None)
    return [(0, -7, 19, WARM)]


def red_bus(b, n):
    C.bus(b, 0, 0.5, 0.0, RED, n)
    patch(b, oval(40, 5.5, 0, 9.4, p=8, parts=28), 0.5, PAVE, V(PAVE) * 1.1, pattern=41, id=13)
    for u, c, h in ((-3, TEAL, 5.0), (15.6, NAVY, 5.4), (17.4, GOLD, 3.8), (-16.5, ORANGE, 5.0)):
        person(b, u, 8.4 if abs(u) < 15 else -1.0 + u * 0.05, 0.4 if abs(u) < 15 else 0, c, -1.2 + u * 0.1, h)
    for x in (-3.5, 2.5, 7.5):                                       # people who ride on the open deck
        if x < 0:
            person(b, x - 5.5, 0.6, 7.5, GOLD, 0, 4.4)
            person(b, x - 7.8, -1.2, 7.5, CREAM, 0, 4.4)
    return [(16, 0, 14, V((1.0, 0.85, 0.55)) * 0.7), (0, -5, 15, V(WARM) * 0.5)]


def ice_cart(b, n):
    F = spot(0, 0)
    slab(b, F, -4.2, 4.2, -2.4, 2.4, 1.6, 5.4, CREAM, rough=0.35, bottom=True)
    paint(b, [F(-4.2, -2.5, 1.8), F(4.2, -2.5, 1.8), F(4.2, -2.5, 3.6), F(-4.2, -2.5, 3.6)], ORANGE, (0, 7), (0, 1), id=6)
    slab(b, F, -4.6, 4.6, -2.8, 2.8, 5.4, 5.8, TEAL, rough=0.3, bottom=True)
    for i in range(4):
        b.cylinder(F(-3 + 2 * i, -0.8, 5.8), 0.75, 0.4, (CREAM, (0.62, 0.20, 0.08), GOLD, (0.25, 0.45, 0.20))[i], 8)
    for d in (-2.7, 2.7):
        way(b, bow(F(-2.2, d, 1.7), (1, 0, 0), (0, 0, 1), 1.6, parts=12), 0.18, RED, 4)
        for a in (0, 1.05, 2.1):
            c, s = 1.6 * math.cos(a), 1.6 * math.sin(a)
            b.bar(F(-2.2 - c, d, 1.7 - s), F(-2.2 + c, d, 1.7 + s), 0.09, RED, 3)
    b.bar(F(3.4, 0, 0), F(3.4, 0, 1.7), 0.2, IRON, 4)
    way(b, [F(4.2, 0, 4.4), F(6.6, 0, 5.0)], 0.2, WOOD, 4)
    parasol(b, 0, 0.4, 12.2, 6.4, TEAL, CREAM, 12, 2.4)
    b.ball((0, 0.4, 15), 0.6, ORANGE, 6)
    person(b, 0.8, 4.2, 0, WHITE, -math.pi / 2, 5.6)
    for x, y, c, h in ((-4.6, -6.0, GOLD, 3.7), (-2.2, -6.6, RED, 3.3), (5.2, -5.6, NAVY, 5.2)):
        person(b, x, y, 0, c, math.pi / 2 - x * 0.06, h)
    for x, y, z in ((-4.1, -5.4, 2.6), (-1.6, -6.0, 2.4)):
        b.cone((x, y, z + 0.6), 0.25, -0.7, (0.6, 0.35, 0.12), 6)
        b.ball((x, y, z + 0.7), 0.34, CREAM, 6)
    if n:
        C.globes(b, (-6, -1.5, 11.6), (6, -1.5, 11.6), 0.9, n, 1.8, 0.35)
    return [(0, -4, 17, WARM)]


def metro(b, n):
    """Stairs that go down to the trains, under an arch of iron and glass"""
    F, green = spot(), (0.035, 0.24, 0.17)
    patch(b, oval(24, 25, p=8, parts=28), 0.3, PAVE, V(PAVE) * 0.8, pattern=41, id=13)
    for u in (-6.2, 6.2):
        slab(b, F, u - 0.7, u + 0.7, -9, 9.6, 0.2, 3.4, CREAM, pattern=3)
        slab(b, F, u - 0.95, u + 0.95, -9.4, 9.9, 3.4, 3.9, PAVE, bottom=True)
        for d in np.linspace(-8.4, 9, 9):
            b.bar(F(u, d, 3.9), F(u, d, 5.8), 0.14, green, 3)
        b.bar(F(u, -8.8, 5.8), F(u, 9.4, 5.8), 0.24, green, 5)
    slab(b, F, -6.9, 6.9, 8.6, 9.8, 0.2, 5.6, CREAM, pattern=3)
    for i in range(5):                                               # the light of the steps gets less and less
        d = -9 + 3.5 * i
        b.quad([F(-5.5, d, 0.40), F(5.5, d, 0.40), F(5.5, d + 2.9, 0.40), F(-5.5, d + 2.9, 0.40)], V(PAVE) * 0.62 ** (i + 0.6), shade=1.0)
        b.quad([F(-5.5, d + 2.9, 0.40), F(5.5, d + 2.9, 0.40), F(5.5, d + 3.5, 0.40), F(-5.5, d + 3.5, 0.40)], (0.02, 0.02, 0.02))
    b.quad([F(-5.5, 8.5, 0.4), F(5.5, 8.5, 0.4), F(5.5, 8.5, 5.0), F(-5.5, 8.5, 5.0)], **lit(n, (1.5, 0.85, 0.32), (0.05, 0.045, 0.04)))
    for u in (-6.2, 6.2):
        way(b, [F(u, -8.8, 3.9), F(u, -8.8, 11), F(u * 0.86, -8.8, 13.4)], 0.42, green, 6)
        way(b, [F(u, -8.8, 9), F(u * 1.35, -9.4, 12.5), F(u * 1.3, -10.2, 15)], 0.28, green, 5)
        b.ball(F(u * 1.3, -10.2, 15.7), 1.05, n=8, **lit(n, (7, 4.2, 1.5), (0.85, 0.52, 0.16)))
    slab(b, F, -5.6, 5.6, -9.3, -8.5, 11.8, 14.8, green, bottom=True, rough=0.4)
    slab(b, F, -5.0, 5.0, -9.4, -9.3, 12.2, 14.4, **lit(n, (1.5, 1.2, 0.75), CREAM))
    for i in range(3):                                               # a train instead of letters
        slab(b, F, -4.2 + 2.9 * i, -1.6 + 2.9 * i, -9.5, -9.4, 12.8, 13.9, green)
        slab(b, F, -3.9 + 2.9 * i, -1.9 + 2.9 * i, -9.58, -9.5, 13.2, 13.7, GOLD)
    P = [[F(u, d, 15.2 + 1.6 * math.cos(u * 0.2)) for u in np.linspace(-8, 8, 9)] for d in (-10.5, -5, 0.5)]
    paint_ = lambda i, j: np.where((j % 2 == 0)[..., None], V((0.10, 0.36, 0.34)), V((0.18, 0.48, 0.45)))
    skin(b, P, paint_, rough=0.12, coat=1.0, shade=0.95)
    way(b, P[0], 0.3, green, 5)
    for u in (-6.2, 6.2):
        b.bar(F(u, 0, 3.9), F(u, 0, 15.8), 0.35, green, 5)
    person(b, *F(-2.6, -9.6, 0.4), RED, 1.4, 5.0)
    person(b, *F(2.4, -4.5, 0.4), NAVY, -1.5, 4.6)
    return [(0, -9, 20, V(WARM) * 1.1)]


def ad_column(b, n):
    b.cylinder((0, 0, 0), 5.6, 0.7, PAVE, 18)
    b.lathe((0, 0, 0.7), [(4.6, 0), (4.6, 1.8), (4.0, 2.2)], (0.42, 0.05, 0.03), 20)
    for k, kind in enumerate(("mountain", "balloon", "bicycle")):     # the first one looks to the paper
        def S(x, y, l, k=k):
            t = V((x, 8.17)) / 8.17 * 8                                # flat parts of 15 degrees
            j = min(int(t[0]), 7)
            p, q = [V((math.cos(a), math.sin(a))) for a in np.radians(210 + 120 * k + 15 * V((j, j + 1)))]
            return (*((3.9 + l) * (p + (q - p) * (t[0] - j))), 3.0 + y)
        poster(b, S, 8.17, 10, kind, n, 8)
    b.lathe((0, 0, 13.0), [(4.0, 0), (5.3, 0.6), (5.3, 1.5), (4.4, 2.0), (3.9, 3.4), (2.4, 4.9), (0.7, 5.6), (0.5, 6.4), (0, 6.5)], (0.42, 0.05, 0.03), 20, rough=0.45)
    b.ball((0, 0, 20), 0.7, GOLD, 8, rough=0.3)
    for i in range(12):
        t = i * math.pi / 6
        b.ball((5.2 * math.cos(t), 5.2 * math.sin(t), 14.0), 0.32, n=4, **lit(n, (4.5, 2.9, 1.2), GOLD))
    person(b, -6.6, -4.2, 0, ORANGE, 0.7, 5.3)
    person(b, 7.0, -2.6, 0, TEAL, 2.7, 5.0)
    bike(b, 8.6, 1.2, 1.3, RED)
    return [(0, -4, 16, V(WARM) * 0.8)]


def balloons(b, n):
    person(b, 0, 0, 0, CREAM, -math.pi / 2, 5.8)
    b.lathe((0, 0, 5.6), [(0.8, 0), (0.8, 0.12), (0.45, 0.15), (0.42, 0.8), (0, 0.85)], RED, 8)
    hand = V((1.0, -0.5, 4.4))
    for i in range(13):
        t, q = i * 2.39996, 3.7 * math.sqrt((i + 0.4) / 13)
        p = V((1.4 + q * math.cos(t), 0.4 + 0.8 * q * math.sin(t), 16.5 - 0.22 * q * q + (i % 3) * 0.9))
        c = (RED, GOLD, TEAL, ORANGE, CREAM, NAVY)[i % 6]
        pod(b, p - (0, 0, 1.75), p + (0, 0, 1.55), 1.35, c, 8, rough=0.18, coat=0.9)
        b.bar(hand, p - (0, 0, 1.75), 0.05, CREAM, 3)
    for x, y, c, h, t in ((-4.4, -2.6, GOLD, 3.6, 0.5), (-6.4, -0.8, NAVY, 5.4, 0.2), (5.2, -2.8, RED, 3.4, 2.6)):
        person(b, x, y, 0, c, t, h)
    p = V((-4.9, -2.9, 8.4))
    pod(b, p - (0, 0, 1.4), p + (0, 0, 1.2), 1.1, ORANGE, 8, rough=0.18, coat=0.9)
    b.bar((-3.9, -2.4, 2.3), p - (0, 0, 1.4), 0.05, CREAM, 3)
    return [(0, -2, 13, V(WARM) * 0.45)]


def cafe_corner(b, n):
    """Tables on a deck of wood under a string of lamps"""
    F = spot()
    for i in range(9):
        slab(b, F, -19, 19, -7 + 1.6 * i, -5.5 + 1.6 * i, 0, 0.6, V(WOOD) * (1.0 + 0.22 * (i % 3)), pattern=3)
    for i, (x, y, c) in enumerate(((-13, -1.5, ORANGE), (0, 0.5, TEAL), (13, -1.5, GOLD))):
        table(b, x, y, CREAM, 3 - i % 2, 0.5 + i)
        parasol(b, x, y, 8.0 + 0.8 * (i % 2), 4.9, c, CREAM, 10, 2.0)
        person(b, x + 2.9 * math.cos(0.5 + i), y + 2.9 * math.sin(0.5 + i), 0.9, (NAVY, RED, TEAL)[i], 0.5 + i + math.pi, 4.7)
    for u in (-18, -6.5, 6.5, 18):
        b.bar(F(u, 6.3, 0), F(u, 6.3, 13), 0.28, WOOD, 5)
        slab(b, F, u - 2.6, u + 2.6, 5.0, 7.0, 0.4, 2.6, (0.16, 0.08, 0.03), pattern=3)
        leaves(b, F(u, 6, 3.6), 2.3, GREENS[b.rng.integers(4)], 8)
    for p, q in ((-18, -6.5), (-6.5, 6.5), (6.5, 18)):
        C.globes(b, F(p, 6.3, 12.8), F(q, 6.3, 12.8), 1.6, n, 2.6, 0.45)
    person(b, 6.5, 2.5, 0.6, WHITE, -1.8, 5.4)
    b.cylinder((5.6, 1.6, 4.0), 0.9, 0.15, GREY, 8)
    return [(-13, -3, 17, V(WARM) * 0.9), (13, -3, 17, V(WARM) * 0.9)]

def street_clock(b, n):
    patch(b, oval(20, 14, p=2.4, parts=22), 0.4, PAVE, V(PAVE) * 0.8, pattern=41, id=13)
    b.lathe((0, 0, 0.4), [(2.4, 0), (2.2, 1.4), (1.1, 2.4), (0.75, 4), (0.6, 13.4), (1.3, 14.4)], NAVY, 10, rough=0.4)
    for e in (0, 1):
        F = spot(0, 0, math.pi * e)
        disc(b, F(0, -1.15, 17.4), V(F(0, -1, 0)) - V(F(0, 0, 0)), 3.45, NAVY, 20)
        picture(b, F, -2.45, 2.45, 14.95, 19.85, 8, NAVY, -1.3)
        way(b, bow(F(0, -1.2, 17.4), V(F(1, 0, 0)) - V(F(0, 0, 0)), (0, 0, 1), 2.6, parts=16), 0.32, GOLD, 5, rough=0.3)
    a = np.linspace(0, 2 * math.pi, 21)
    skin(b, [[(3.45 * math.cos(t), d, 17.4 + 3.45 * math.sin(t)) for t in a] for d in (-1.15, 1.15)], NAVY, rough=0.4)
    b.cone((0, 0, 20.7), 1.0, 2.6, GOLD, 8, rough=0.3)
    for e in (-1, 1):
        flowers(b, e * 5.8, 0.5, 5.5, 5, 0.5, ((RED, CREAM), (GOLD, ORANGE))[e > 0], 9, 0.7)
        way(b, bow((e * 1.7, 0, 12.6), (1, 0, 0), (0, 0, 1), 1.1, parts=8), 0.17, GOLD, 4, rough=0.3)
    person(b, 2.6, -5.0, 0.4, TEAL, 1.7, 5.2)
    person(b, -10.8, -2.0, 0, ORANGE, 0.5, 5.0)
    pigeon(b, -3.4, -5.0, 0.4, True)
    return [(0, -3, 17, V(WARM) * 0.7)]


def delivery_van(b, n):
    F, y = spot(-3, 1), (0.80, 0.44, 0.03)
    slab(b, F, -10, 5, -3.6, 3.6, 1.3, 9.6, y, rough=0.3, coat=0.6, bottom=True)
    slab(b, F, -10.1, 5.1, -3.7, 3.7, 3.4, 4.3, CREAM, rough=0.3)
    slab(b, F, -9.8, 4.8, -3.4, 3.4, 9.6, 10.0, CREAM, rough=0.4)
    for e in (0, 1):                                                 # the cab with its slanting pane
        G = spot(-3, 1, math.pi * e)
        S = 1 if e == 0 else -1
        P = [G(S * 5, -3.5, 1.3), G(S * 10.6, -3.5, 1.3), G(S * 10.6, -3.5, 4.6), G(S * 8.6, -3.5, 5.0), G(S * 6.8, -3.5, 8.4), G(S * 5, -3.5, 8.6)]
        b.add(P, np.tile(V(G(0, -1, 0)) - V(G(0, 0, 0)), (6, 1)), [(0, i, i + 1) for i in range(1, 5)], y, rough=0.3, coat=0.6)
        b.quad([G(S * 5.5, -3.6, 5.2), G(S * 8.1, -3.6, 5.2), G(S * 6.6, -3.6, 7.9), G(S * 5.5, -3.6, 7.9)], DARK, rough=0.08, coat=1.0)
        for u in (-6.6, 7.4):
            wheel(b, G, S * u, -3.7, 1.5)
    for p, q, c in (((10.6, 1.3), (10.6, 4.6), y), ((10.6, 4.6), (8.6, 5.0), y), ((8.6, 5.0), (6.8, 8.4), DARK), ((6.8, 8.4), (5, 8.6), y)):
        b.quad([F(p[0], -3.5, p[1]), F(p[0], 3.5, p[1]), F(q[0], 3.5, q[1]), F(q[0], -3.5, q[1])], c, rough=0.1 if c == DARK else 0.3, coat=1.0)
    for d in (-2.6, 2.6):
        b.ball(F(10.6, d, 3.2), 0.6, n=8, **lit(n, (4, 3.3, 2.1), CREAM))
    picture(b, F, -5, -0.4, 4.6, 9.2, 65, (0.42, 0.14, 0.03), -3.85)
    for x, y_, z, w, h, t in ((-16.5, -1.5, 0, 3.6, 3.0, 0.1), (-16.2, -1.4, 3.0, 2.8, 2.4, 0.4), (-13.0, -4.6, 0, 2.8, 2.2, -0.2), (9.2, -5.6, 1.1, 2.6, 2.4, 0.1), (9.1, -5.6, 3.5, 2.0, 1.8, 0.3)):
        b.box((x, y_, z), (w, w * 0.8, h), (0.50, 0.31, 0.14), t, pattern=3)
        b.box((x, y_, z + 0.02), (w * 0.2, w * 0.83, h + 0.02), (0.72, 0.60, 0.38), t)
    person(b, 5.4, -5.6, 0, NAVY, 0.0, 5.4)                           # with his trolley
    way(b, [(6.6, -5.2, 3.6), (7.6, -5.2, 1.0), (10.6, -5.2, 1.0)], 0.15, RED, 4)
    b.bar((7.7, -6.8, 0.6), (7.7, -4.4, 0.6), 0.6, DARK, 8)
    person(b, -18.8, -4.4, 0, RED, 0.7, 5.0)
    return [(0, -6, 17, V(WARM) * 0.6)]


def green_giraffe(b, n):
    """Bushes cut like a giraffe and her child"""
    patch(b, oval(27, 18, p=3, parts=26), 0.45, LAWN, PAVE, pattern=21)
    k = dict(pattern=21, rough=0.9)
    for x, y, s, c in ((-1.5, 2.5, 1.0, GREENS[1]), (-8.6, -1.5, 0.52, GREENS[3])):
        P = lambda u, z, d=0.0: (x + u * s, y + d * s, 0.45 + z * s)
        pod(b, P(-3.6, 7.2), P(3.4, 9.2), 2.2 * s, c, 10, **k)
        way(b, [P(2.0, 9.0), P(3.9, 14.0), P(4.6, 18.6)], 0.95 * s, c, 8, **k)
        pod(b, P(1.4, 7.6), P(4.6, 14.5), 1.35 * s, c, 8, **k)
        pod(b, P(3.6, 19.6), P(7.4, 18.2), 1.15 * s, c, 8, **k)
        for e in (-1, 1):
            b.bar(P(4.4, 19.8, e * 0.5), P(4.2, 21.6, e * 0.6), 0.2 * s, WOOD, 4)
            b.ball(P(4.2, 21.7, e * 0.6), 0.42 * s, ORANGE, 4)
            pod(b, P(4.2, 19.3, e * 0.7), P(3.4, 20.0, e * 2.0), 0.4 * s, c, 4, **k)
            b.ball(P(5.4, 19.5, e * 0.95), 0.27 * s, DARK, 4)
            for u in (-2.8, 2.4):
                b.lathe(P(u, 0, e * 1.1), [(0.75 * s, 0), (0.62 * s, 4 * s), (0.95 * s, 7.4 * s)], c, 7, **k)
        way(b, [P(-3.4, 8.4), P(-4.8, 7.0), P(-4.9, 4.8)], 0.25 * s, c, 4, **k)
    for i in range(9):                                               # flowers around their feet
        a = -2.9 + 0.33 * i
        b.ball((10.4 * math.cos(a), 7.0 * math.sin(a), 0.9), 0.85, (RED, GOLD, CREAM)[i % 3], 6, pattern=21, bumps=0.15)
    person(b, 9.6, -4.2, 0.5, NAVY, 2.4, 5.2)
    person(b, 7.8, -5.4, 0.5, RED, 2.2, 3.4)
    if n:
        b.ball((3, -4.5, 0.9), 0.45, (6, 4.4, 2.2), 6, pattern=255)
    return [(2, -4, 14, V(WARM) * 0.9)]


def musicians(b, n):
    patch(b, oval(25, 15, 0, 1.5, p=2.4, parts=22), 1.1, V(WOOD) * 1.3, CREAM, 0.6)
    for x, y, c, t, h in ((-7.5, 1, RED, -1.3, 5.4), (-0.5, 3, CREAM, -1.6, 5.8), (6.5, 1, TEAL, -1.9, 5.4)):
        person(b, x, y, 1.1, c, t, h)
        b.lathe((x, y, 1.1 + h * 0.985), [(0.85, 0), (0.85, 0.12), (0.5, 0.16), (0.46, 0.75), (0, 0.8)], DARK, 8)
    w = (0.45, 0.19, 0.05)                                            # a big bass, an accordion, a horn
    pod(b, (0.9, 1.6, 1.5), (1.1, 1.8, 4.2), 1.15, w, 8, flat=1.0, rough=0.25, coat=0.8)
    pod(b, (1.05, 1.7, 3.2), (1.15, 1.9, 5.6), 0.85, w, 8, rough=0.25, coat=0.8)
    b.bar((1.1, 1.8, 5.2), (1.3, 2.1, 8.6), 0.2, DARK, 4)
    for i in range(6):
        b.box((-8.7 + 0.42 * i, -0.4, 3.6), (0.3, 1.0, 1.9 - 0.1 * (i % 2)), (RED, CREAM)[i % 2], 0.1, bottom=True)
    way(b, [(6.3, 0.4, 5.0), (5.6, -0.6, 4.4), (5.0, -1.6, 3.4)], 0.2, GOLD, 5, rough=0.25)
    b.lathe((4.9, -1.8, 2.9), [(0.1, 0), (0.35, 0.3), (1.0, 1.0)], GOLD, 8, rough=0.25)
    for x in (-11, 11):
        b.bar((x, 5.5, 0), (x, 5.5, 13), 0.28, WOOD, 5)
    C.globes(b, (-11, 5.5, 12.8), (11, 5.5, 12.8), 1.6, n, 2.6, 0.45)
    C.bunting(b, (-11, 5.5, 10.6), (11, 5.5, 10.6), 1.4, [RED, CREAM, TEAL, GOLD], 3.2)
    b.lathe((-2.4, -4.6, 1.1), [(1.1, 0), (0.9, 0.1), (0.55, 0.12), (0.6, 0.7)], DARK, 8)
    for x, y, c, t, h in ((-6, -8.4, NAVY, 1.5, 5.2), (-3.8, -8.8, ORANGE, 1.4, 5.0), (3.6, -8.6, GOLD, 1.7, 5.3), (9.6, -7.4, RED, 2.1, 3.6)):
        person(b, x, y, 0, c, t, h)
    return [(0, -3, 18, V(WARM) * 1.0)]


def chess_corner(b, n):
    patch(b, oval(33, 21, p=3, parts=24, wob=0.03), 0.35, V(SANDY) * 0.9, PAVE, pattern=3)
    tree(b, 1, 6, 23, (0.60, 0.21, 0.015), "low", 0.3, 7 if n else 0)
    for x, y, t in ((-9.5, -2.5, 0.1), (8.5, -3.2, -0.15)):
        F = spot(x, y, t, 0.35)
        b.lathe(F(0, 0, 0), [(1.1, 0), (0.6, 0.8), (0.6, 2.6)], PAVE, 8)
        slab(b, F, -1.9, 1.9, -1.9, 1.9, 2.6, 3.1, CREAM, bottom=True)
        paint(b, [F(-1.6, -1.6, 3.2), F(1.6, -1.6, 3.2), F(1.6, 1.6, 3.2), F(-1.6, 1.6, 3.2)], DARK, (0, 8), (0, 8), id=10, shade=1.0)
        for i in range(8):
            b.lathe(F(-1.4 + 0.8 * (i % 4), (-1.2, -0.3, 0.9)[i % 3], 3.2), [(0.2, 0), (0.1, 0.5), (0, 0.85)], (WHITE, (0.20, 0.06, 0.02))[i % 2], 4)
        for e in (-1, 1):
            slab(b, F, e * 4.1 - 1.0, e * 4.1 + 1.0, -1.1, 1.1, 0, 1.9, WOOD, pattern=3)
            person(b, *F(e * 3.9, 0, 0.9), ((TEAL, RED), (GOLD, NAVY))[x > 0][e > 0], t + (0 if e < 0 else math.pi), 4.8)
    person(b, -1.0, -4.4, 0.4, CREAM, 0.2, 5.3)
    for i in range(16):                                              # leaves that have fallen
        a, q = i * 2.4, 2.0 + 0.72 * i
        b.box((1 + min(q, 13) * math.cos(a), 1 + 0.55 * q * math.sin(a), 0.36), (0.8, 0.5, 0.08), (0.68, 0.27, 0.02), a)
    return [(0, -3, 16, V(WARM) * 0.6)]

# ---- row 2: whole houses and gardens, 84 to 166 cm from the paper
def mansard(b, F, u0, u1, d0, d1, z, h, color, n, count=3, lean=0.24):
    """A steep roof with windows in it"""
    e = (d1 - d0) * lean
    lo, hi = [(u0, d0), (u1, d0), (u1, d1), (u0, d1)], [(u0 + e, d0 + e), (u1 - e, d0 + e), (u1 - e, d1 - e), (u0 + e, d1 - e)]
    for i in range(4):
        j = (i + 1) % 4
        b.quad([F(*lo[i], z), F(*lo[j], z), F(*hi[j], z + h), F(*hi[i], z + h)], color, pattern=3, rough=0.6)
    b.quad([F(*q, z + h) for q in hi], V(color) * 0.8)
    for i in range(count):
        u = u0 + (u1 - u0) * (i + 0.5) / count
        w = min((u1 - u0) / count * 0.24, 2.6)
        slab(b, F, u - w, u + w, d0 + 0.5, d0 + e, z + h * 0.12, z + h * 0.66, CREAM)
        slab(b, F, u - w * 1.25, u + w * 1.25, d0 + 0.1, d0 + e, z + h * 0.66, z + h * 0.76, V(color) * 1.3, bottom=True)
        b.quad([F(u - w * 0.7, d0 + 0.4, z + h * 0.18), F(u + w * 0.7, d0 + 0.4, z + h * 0.18), F(u + w * 0.7, d0 + 0.4, z + h * 0.6), F(u - w * 0.7, d0 + 0.4, z + h * 0.6)], **lit(n, (1.5, 0.92, 0.38), (0.05, 0.06, 0.08)))


def chimney(b, F, u, d, z, h=5.0):
    slab(b, F, u - 1.4, u + 1.4, d - 1.0, d + 1.0, z, z + h, V(BRICK) * 0.9, pattern=3)
    slab(b, F, u - 1.7, u + 1.7, d - 1.3, d + 1.3, z + h, z + h + 0.6, PAVE, bottom=True)
    for q in (-0.7, 0.7):
        b.cylinder(F(u + q, d, z + h + 0.6), 0.42, 1.4, (0.45, 0.19, 0.09), 6)


def brownstones(b, n):
    F = spot(0, 0)
    for i, (u0, u1, h, kind, col, dc) in enumerate(((-33, -11, 40, STONE, BROWN, TEAL), (-11, 11, 46, STONE, (0.56, 0.40, 0.22), RED), (11, 33, 37, LOFT, (0.42, 0.12, 0.06), NAVY))):
        block(b, F, u0, u1, -2, 18, 0, h, kind, col, 3 + 7 * i, (7.3, 10.5), edge=0.9)
        z = (31, 35, 28)[i]
        block(b, F, u0 + 1.6, u0 + 11, -5.5, -2, 0, z, kind, V(col) * 1.08, 9 + i, (4.7, 10.3), edge=0.5)                            # the bay
        for k in range(6):                                           # the stoop
            slab(b, F, u0 + 13, u0 + 20.4, -13.5 + 2.0 * k, -1.9, 0.9 * k, 0.9 * (k + 1), V(col) * 1.25 + 0.05, pattern=3)
        for u in (u0 + 13, u0 + 20.4):
            way(b, [F(u, -13.4, 0.8), F(u, -13.4, 4.4), F(u, -3.0, 9.0)], 0.22, IRON, 4)
            for k in (1, 2, 3, 4):
                b.bar(F(u, -13.4 + 2.2 * k, 0.9 * k), F(u, -13.4 + 2.2 * k, 4.4 + 0.97 * k), 0.13, IRON, 3)
        door(b, F, u0 + 16.7, 4.6, 8.2, dc, n, 5.4, -2)
        slab(b, F, u0 + 13.2, u0 + 20.2, -4.2, -2, 15.0, 16.0, V(col) * 1.4 + 0.05, bottom=True)
        b.ball(F(u0 + 13.4, -3, 12.0), 0.5, n=6, **lit(n, (6, 3.9, 1.6), CREAM))
        fence(b, (u0 + 0.8, -11.5), (u0 + 12.2, -11.5), 3.2, 1.9)
        for k in range(3):
            b.ball(F(u0 + 2.8 + 3.6 * k, -8.6, 1.3), 1.9, V(GREENS[(i + k) % 4]), 8, squash=0.9, bumps=0.2, pattern=21)
        b.ball(F(u0 + 4.6, -10.0, 2.2), 0.9, (RED, GOLD, ORANGE)[i], 6, pattern=21, bumps=0.2)
        for u in np.linspace(u0 + 1.5, u1 - 1.5, 7):                 # brackets below the edge of the roof
            slab(b, F, u - 0.5, u + 0.5, -3.4, -2, h - 2.4, h, V(col) * 1.4 + 0.05, bottom=True, top=False)
        chimney(b, F, (u0 + 4, u1 - 4, u1 - 5)[i], 8, h + 1.6)
    C.tank(b, F(1, 9, 47.6), 0.62)
    person(b, *F(-14.5, -10.2, 1.0), RED, 1.0, 5.0)
    person(b, *F(9.2, -15.5, 0), TEAL, 0.2, 5.2)
    dog(b, 12.4, -15.6, 0.0, (0.50, 0.30, 0.12))
    return [(-16, -12, 24, WARM), (16, -12, 24, WARM)]


def corner_cafe(b, n):
    F = spot()
    block(b, F, -27, 14, -2, 18, 10, 27, PAINTED, CREAM, 8, (8.2, 8.5), edge=0.9)
    slab(b, F, -26.6, 14, -1.6, 17.6, 0, 10, V(TEAL) * 0.7)
    C.shops(b, F, -27, 9, -2, n, 10, 18, 9)
    mansard(b, F, -27, 14, -2, 18, 28.5, 8.5, (0.40, 0.13, 0.06), n, 4)
    x, y = 17.5, 5.0                                                  # the round corner with a roof like a hat
    C.rounded(b, x, y, 9.5, 0, 10, C.SHOP, V(TEAL) * 0.8, 3, 12, (5, 10))
    b.lathe((x, y, 9.8), [(9.6, 0), (11.4, 0.6), (11.4, 1.8), (9.6, 2.2)], CREAM, 16)
    C.rounded(b, x, y, 9.5, 11.5, 36, PAINTED, CREAM, 14, 9, (6.6, 8.5))
    b.lathe((x, y, 36), [(9.5, 0), (11.0, 0.7), (11.0, 1.8), (9.2, 2.6), (7.4, 7), (4.4, 10.5), (1.6, 13.2), (1.0, 15.2), (0.4, 16.5), (0, 20)], (0.40, 0.13, 0.06), 16, rough=0.6)
    for i in range(9):
        a0, a1 = -2.75 + 0.27 * i, -2.75 + 0.27 * (i + 1)             # awning around the corner
        f = lambda t, r, z: (x + r * math.cos(t), y + r * math.sin(t), z)
        paint(b, [f(a0, 14.6, 6.4), f(a1, 14.6, 6.4), f(a1, 9.8, 9.2), f(a0, 9.8, 9.2)], ORANGE, (0, 2), (0, 1), id=6, shade=1.0)
    patch(b, oval(60, 12, 0, -14.5, p=8, parts=28), 0.4, V(PAVE) * 1.05, V(PAVE) * 0.8, pattern=41, id=13)
    for i, u in enumerate((-22, -9, 5, 19)):
        table(b, u, -13.6, CREAM, 2, 0.3 * i)
        person(b, u + 2.9 * math.cos(0.3 * i), -13.6 + 2.9 * math.sin(0.3 * i), 1.2, (RED, NAVY, GOLD, TEAL)[i], math.pi, 4.4)
        if i % 3:
            parasol(b, u, -13.6, 8.2, 5.0, (RED, TEAL)[i % 2], CREAM, 10, 1.8)
    person(b, -2, -12, 0.5, WHITE, -1.2, 5.4)
    C.globes(b, F(-29, -18, 10.5), F(-2, -18, 10.5), 1.8, n, 4.0, 0.5)
    C.globes(b, F(-2, -18, 10.5), F(28, -18, 10.5), 1.8, n, 4.0, 0.5)
    for u in (-29, -2, 28):
        b.bar(F(u, -18, 0), F(u, -18, 11), 0.25, IRON, 5)
        b.cylinder(F(u, -18, 0), 1.3, 2.0, (0.42, 0.18, 0.09), 8, r2=1.7)
        leaves(b, F(u, -18, 3.0), 1.9, GREENS[1], 8)
    return [(-14, -14, 24, V(WARM) * 1.1), (15, -13, 24, V(WARM) * 1.1)]


def old_gables(b, n):
    """Narrow painted houses with stepped gables: books, bread, flowers"""
    F = spot()
    for i, (u0, u1, h, col, seed) in enumerate(((-31, -11, 30, (0.05, 0.27, 0.29), 8), (-11, 10, 37, (0.60, 0.20, 0.07), 7), (10, 30, 28, OCHRE, 5))):
        d, w = (0, -1.2, 0.6)[i], u1 - u0
        block(b, F, u0, u1, d, 20, 10, h, PAINTED, col, 4 + 5 * i, (6.8, 9), edge=0.5)
        slab(b, F, u0 + 0.3, u1 - 0.3, d + 0.3, 19.6, 0, 10, V(col) * 0.6)
        C.shops(b, F, u0 + 0.6, u1 - 0.6, d, n, 9.6, 18, seed)
        for k in range(4):
            a, c = u0 + w * 0.125 * k, u1 - w * 0.125 * k
            slab(b, F, a, c, d, d + 2.4, h + 3.6 * k, h + 3.6 * (k + 1), col, pattern=3)
            slab(b, F, a - 0.4, c + 0.4, d - 0.4, d + 2.8, h + 3.6 * (k + 1), h + 3.6 * (k + 1) + 0.7, CREAM, bottom=True)
        m = (u0 + u1) / 2
        for e in (-1, 1):
            P = [F(m + e * w / 2, d + 2, h + 1), F(m + e * w / 2, 20, h + 1), F(m, 20, h + 13), F(m, d + 2, h + 13)]
            b.quad(P if e > 0 else P[::-1], (0.42, 0.13, 0.06), pattern=3, rough=0.8)
        b.add([F(u0, 20, h + 1), F(u1, 20, h + 1), F(m, 20, h + 13)], np.tile((0, 1.0, 0), (3, 1)), [(0, 1, 2)], col)
        for q, z0, z1 in ((0, 2.4, 9.0),):
            slab(b, F, m - 2.5, m + 2.5, d - 0.3, d, h + z0 - 0.7, h + z1 + 0.7, CREAM)
            slab(b, F, m - 1.8, m + 1.8, d - 0.45, d, h + z0, h + z1, **lit(n, (1.6, 1.0, 0.42), (0.05, 0.06, 0.08)))
        b.bar(F(m, d - 0.2, h + 12.6), F(m, d - 3.0, h + 12.6), 0.25, WOOD, 4)
    for u, col in ((-29, RED), (-18, GOLD), (27, TEAL)):              # book boxes, tubs
        slab(b, F, u - 2, u + 2, -10.5, -8.5, 0, 2.6, WOOD, pattern=3)
        for k in range(5):
            slab(b, F, u - 1.7 + 0.7 * k, u - 1.15 + 0.7 * k, -10.2, -8.8, 2.6, 3.6 + 0.3 * (k % 2), CLOTH[(k + int(u)) % 6])
    for u in (-4, 13):
        b.lathe(F(u, -10, 0), [(1.5, 0), (2, 2.6), (0, 2.5)], (0.42, 0.18, 0.09), 10)
        b.ball(F(u, -10, 4.4), 2.3, GREENS[2], 10, bumps=0.08, pattern=21)
    person(b, -24, -11.6, 0, ORANGE, 1.6, 5.2)
    person(b, 5, -11, 0, NAVY, 2.2, 5.2)
    person(b, 3, -12, 0, GOLD, 0.4, 3.7)
    bike(b, 20.5, -10.4, 0.05, RED)
    return [(-15, -9, 25, WARM), (15, -9, 25, WARM)]


def fire_house(b, n):
    F = spot()
    block(b, F, -29, 13, 0, 22, 0, 23, STONE, V(BRICK) * 1.15, 5, (6, 11.5), edge=1.0, trim=CREAM)
    slab(b, F, -29.4, 13.4, -0.5, 0, 0, 13.4, V(CREAM) * 0.95, pattern=3)
    block(b, F, 13, 25, -2, 12, 0, 42, STONE, V(BRICK) * 1.25, 11, (6, 10.5), edge=0.9, trim=CREAM)                 # the tower with the bell
    for u in (13.8, 24.2):
        for d in (-1.2, 11.2):
            slab(b, F, u - 0.9, u + 0.9, d - 0.9, d + 0.9, 43, 50, CREAM)
    b.lathe(F(19, 5, 44.0), [(2.6, 0), (2.2, 1.0), (1.7, 3.2), (0.8, 4.4), (0, 4.6)], GOLD, 10, rough=0.3)
    slab(b, F, 12.4, 25.6, -2.6, 12.6, 50, 51, CREAM, bottom=True)
    b.lathe(F(19, 5, 51), [(9.6, 0), (6.0, 3.6), (0, 8.5)], (0.12, 0.14, 0.17), 4, smooth=False, turn=math.pi / 4)
    b.quad([F(16.4, -2.2, 1), F(21.6, -2.2, 1), F(21.6, -2.2, 10), F(16.4, -2.2, 10)], RED, rough=0.4)
    for i, u in enumerate((-22, -8.2)):
        if i == 0:                                                   # closed: red with panes
            slab(b, F, u - 5.4, u + 5.4, -0.8, 0, 0, 11, RED, rough=0.4)
            for k in range(4):
                slab(b, F, u - 4.9 + 2.55 * k, u - 2.75 + 2.55 * k, -0.95, 0, 6.6, 10, **lit(n, (1.5, 0.9, 0.36), (0.06, 0.08, 0.10)))
        else:
            b.quad([F(u - 5.4, -0.7, 0), F(u + 5.4, -0.7, 0), F(u + 5.4, -0.7, 11), F(u - 5.4, -0.7, 11)], **lit(n, (0.95, 0.55, 0.22), (0.045, 0.04, 0.04)))
        slab(b, F, u - 6.2, u + 6.2, -1.2, 0, 11, 12.2, GOLD, rough=0.4)
        b.ball(F(u, -1.6, 14.6), 0.8, n=8, **lit(n, (6, 1.6, 0.5), RED))
    f, k = spot(-8.2, -10.5), 4.0                                     # the engine comes out
    slab(b, f, -k, k, 0, 11, 1.4, 8.2, RED, rough=0.25, coat=0.8, bottom=True)
    slab(b, f, -k - 0.1, k + 0.1, -0.15, 11, 3.2, 4.0, CREAM, rough=0.3)
    slab(b, f, -k - 0.2, k + 0.2, -0.7, 0.6, 1.0, 2.2, GREY, rough=0.3, metal=0.6)
    b.quad([f(-k + 0.5, -0.2, 4.6), f(k - 0.5, -0.2, 4.6), f(k - 0.5, -0.2, 7.6), f(-k + 0.5, -0.2, 7.6)], DARK, rough=0.06, coat=1.0)
    for u in (-3, 3):
        b.quad([f(u - 0.7, -0.75, 2.3), f(u + 0.7, -0.75, 2.3), f(u + 0.7, -0.75, 3.3), f(u - 0.7, -0.75, 3.3)], **lit(n, (4, 3.4, 2.2), CREAM))
        b.cylinder(f(u * 0.8, 0.9, 8.2), 0.6, 0.8, n=8, **lit(n, (6, 1.0, 0.3), ORANGE))
        for e, dd in ((-1, 2.4), (1, 2.4)):
            b.bar(f(e * k * 0.8, dd, 1.5), f(e * (k + 0.12), dd, 1.5), 1.5, (0.02, 0.02, 0.02), 10)
    for u in (-1.3, 1.3):
        b.bar(f(u, -1.0, 9.6), f(u, 12, 9.0), 0.22, WHITE, 4)
    for d in np.linspace(-0.6, 11, 8):
        b.bar(f(-1.3, d, 9.5), f(1.3, d, 9.5), 0.14, WHITE, 3)
    for u, c in ((-16.5, NAVY), (-1.2, NAVY)):
        person(b, *F(u, -9 + abs(u) * 0.2, 0), c, -1.3, 5.4)
        b.lathe(F(u, -9 + abs(u) * 0.2, 5.1), [(0.75, 0), (0.5, 0.3), (0, 0.75)], RED, 8)
    C.flag(b, *F(-26, 2, 24.8), 15, (RED, CREAM), 0.62, 0.2)
    b.ribbon([(-15.0, -13.5), (-15.0, -0.6)], 0.5, GOLD, 0.14, shade=1.0)
    b.ribbon([(-1.2, -13.5), (-1.2, -0.6)], 0.5, GOLD, 0.14, shade=1.0)
    tree(b, 31, 1, 24, GREENS[0], "tall")
    return [(-14, -10, 25, WARM), (19, -8, 14, V(WARM) * 0.8)]


def grand_hotel(b, n):
    F = spot()
    block(b, F, -18, 18, 0, 24, 0, 44, STONE, (0.66, 0.54, 0.36), 6, (6, 8.8), edge=1.1, trim=CREAM)
    block(b, F, -6, 6, -1.6, 0, 11, 46, STONE, CREAM, 21, (6, 8.8), edge=0.6)
    mansard(b, F, -18, 18, 0, 24, 45.7, 12.5, (0.10, 0.15, 0.20), n, 5)
    for u in (-14.6, 14.6):
        b.cone(F(u, 3.6, 57.9), 1.3, 3.8, GOLD, 6)
    slab(b, F, -18.4, 18.4, -0.6, 0, 0, 10, V(NAVY) * 0.9)
    for u in (-14, -9.4, 9.4, 14):
        slab(b, F, u - 1.8, u + 1.8, -0.8, 0, 1.4, 8.6, **lit(n, (1.5, 0.9, 0.36), (0.16, 0.10, 0.06)))
        paint(b, [F(u - 2.2, -3.6, 7.0), F(u + 2.2, -3.6, 7.0), F(u + 2.2, -0.7, 9.4), F(u - 2.2, -0.7, 9.4)], NAVY, (0, 3), (0, 1), id=6, shade=1.0)
        slab(b, F, u - 2, u + 2, -2.4, -0.9, 0, 1.3, CREAM)
        flowers(b, u, -1.7, 3.8, 1.6, 1.4, (RED, GOLD), 6, 0.55)
    slab(b, F, -6, 6, -10, 0, 10.0, 11.6, NAVY, bottom=True, rough=0.4)                                             # the roof over the entrance
    paint(b, [F(-6, -10.1, 10.0), F(6, -10.1, 10.0), F(6, -10.1, 11.6), F(-6, -10.1, 11.6)], NAVY, (0, 8), (0, 1), id=4)
    for u in (-5.3, 5.3):
        b.lathe(F(u, -9.4, 0), [(0.7, 0), (0.42, 0.8), (0.42, 10)], GOLD, 8, rough=0.3)
        b.ball(F(u, -9.4, 12.4), 0.8, n=8, **lit(n, (6, 4, 1.7), GOLD))
        tree(b, u * 1.35, -5, 8.5, GREENS[2], "ball", 1.0)
        b.lathe(F(u * 1.35, -5, 0), [(1.2, 0), (1.5, 1.7), (0, 1.6)], CREAM, 8)
    door(b, F, 0, 6, 8.4, (0.35, 0.16, 0.06), n, 0, -1.6)
    b.quad([F(-2.6, -15, 0.14), F(2.6, -15, 0.14), F(2.6, -1.6, 0.14), F(-2.6, -1.6, 0.14)], (0.42, 0.02, 0.015), shade=1.0, rough=0.9)
    picture(b, F, -2.4, 2.4, 47.0, 51.8, 70, NAVY, -1.8)
    slab(b, F, -2.7, 2.7, -1.7, 0.4, 46.6, 52.2, GOLD, rough=0.35)
    for u, c in ((-12, (RED, CREAM)), (12, (TEAL, GOLD))):
        b.bar(F(u, -0.5, 13), F(u, -4.4, 18.5), 0.22, WHITE, 4)
        skin(b, [[F(u + 5.0 * q, -4.2 - 0.6 * math.sin(6 * q), 14.6 + 3.2 * t - 0.8 * q) for q in np.linspace(0, 1, 6)] for t in (0, 0.5, 1)], lambda i, j: np.where((i * 3 > j)[..., None], V(c[0]), V(c[1])), shade=0.95)
    b.toy_car(F(12, -12.4, 0), math.pi, DARK, 1.0 if n else 0.0)
    person(b, *F(3.6, -11.2, 0), RED, -1.4, 5.4)
    person(b, *F(-3.8, -12.6, 0), CREAM, 0.8, 5.2)
    slab(b, spot(-6.0, -12.6, 0.4), -0.9, 0.9, -0.5, 0.5, 0, 2.6, (0.40, 0.20, 0.08))
    return [(0, -11, 24, V(WARM) * 1.25), (-14, -6, 15, V(WARM) * 0.6)]


def cinema(b, n):
    F = spot()
    block(b, F, -24, 24, 0, 24, 0, 32, BANDS, (0.50, 0.13, 0.05), 3, (12, 11), edge=0.9, trim=CREAM)
    slab(b, F, -18, 18, -1.0, 0.5, 14, 38, CREAM, pattern=3)
    for k, (w, z) in enumerate(((13, 38), (8.5, 40.4), (4.5, 42.8))):  # steps to the top, as old cinemas had
        slab(b, F, -w, w, -1.0, 3, z, z + 2.4, (CREAM, GOLD, RED)[k])
    slab(b, F, -14.6, 14.6, -1.5, -0.9, 18.4, 35.6, IRON)
    poster(b, lambda x, y, l: F(x - 13.6, -1.6 - l, 19.4 + y), 27.2, 15.2, "boat", n)
    for u in (-9, 0, 9):
        b.bar(F(u, -1.2, 36), F(u, -4.4, 37), 0.18, IRON, 3)
        slab(b, F, u - 1.3, u + 1.3, -5, -4, 36.4, 37.1, bottom=True, **lit(n, (5, 3.6, 1.9), GREY))
    slab(b, F, -20, 20, -10, 0, 10, 15.6, RED, bottom=True, rough=0.4)
    for z in (10, 14.3):
        picture(b, F, -20, 20, z, z + 1.3, 4, RED, -10.15, (0, 30), (0, 1))
    for u, s in ((-20.15, 1), (20.15, -1)):
        P = [F(u, 0, 10), F(u, -10, 10), F(u, -10, 15.6), F(u, 0, 15.6)]
        paint(b, P if s > 0 else [P[1], P[0], P[3], P[2]], RED, (0, 7), (0, 4), id=4)
    paint(b, [F(-20, -10, 9.95), F(-20, 0, 9.95), F(20, 0, 9.95), F(20, -10, 9.95)], V(GOLD), (0, 7), (0, 28), id=4)
    slab(b, F, -18.4, 18.4, -10.4, -10.1, 11.5, 14.1, **lit(n, V(CREAM) * 1.6, V(CREAM) * 1.1))
    for i, u in enumerate((-13, -4.4, 4.4, 13)):                       # signs, no letters
        picture(b, F, u - 1.15, u + 1.15, 11.65, 13.95, (72, 70, 64, 71)[i], NAVY, -10.5)
    for i in range(4):
        door(b, F, -9 + 6 * i, 4.6, 8, V(GOLD) * 0.8, n, 0, 0)
    for u in (-19.5, 19.5):
        slab(b, F, u - 2.2, u + 2.2, -0.7, 0, 2.4, 8.8, IRON)
        poster(b, lambda x, y, l: F(u - 1.9 + x, -0.8 - l, 2.8 + y), 3.8, 5.6, ("mountain", "balloon")[u > 0], n)
    slab(b, F, 20.6, 22.6, -8, 0, 16, 50, RED, bottom=True)            # the upright sign
    for u, s in ((20.5, 1), (22.7, -1)):
        P = [F(u, 0, 16), F(u, -8, 16), F(u, -8, 50), F(u, 0, 50)]
        paint(b, P if s > 0 else [P[1], P[0], P[3], P[2]], RED, (0, 4), (0, 17), id=4)
    picture(b, F, 20.6, 22.6, 16, 50, 4, RED, -8.1, (0, 1), (0, 17))
    b.ball(F(21.6, -4, 52.4), 2.4, n=10, **lit(n, (3.2, 2.0, 0.6), GOLD))
    b.quad([F(-4, -15, 0.14), F(4, -15, 0.14), F(4, 0, 0.14), F(-4, 0, 0.14)], (0.42, 0.02, 0.015), shade=1.0, rough=0.9)
    for i in range(3):
        for e in (-1, 1):
            b.cylinder(F(e * 4.6, -14 + 4.4 * i, 0), 0.25, 3, GOLD, 6, rough=0.3)
            if i:
                way(b, [F(e * 4.6, -18.4 + 4.4 * i, 2.8), F(e * 4.6, -16.2 + 4.4 * i, 1.9), F(e * 4.6, -14 + 4.4 * i, 2.8)], 0.16, RED, 4)
    for i, (u, d) in enumerate(((-2, -12.5), (0.6, -11.4), (-8.4, -11.6), (-10.4, -11.8), (-12.4, -11.6), (9.5, -12.4), (11, -11.8))):
        person(b, *F(u, d, 0), CLOTH[i % 6], 0.4 * i, 4.6 + 0.3 * (i % 3))
    return [(0, -10, 34, (1.45, 0.82, 0.32))]


def slim_tower(b, n):
    F = spot()
    block(b, F, -13, 7, 0, 18, 11, 56, GLASS, (0.05, 0.27, 0.36), 4, (5, 5.6), edge=0.7, trim=CREAM)
    slab(b, F, 7, 12.5, 2, 16, 0, 61, ORANGE, pattern=3)              # the lift shaft
    for z in np.arange(13, 58, 5.6):
        slab(b, F, 8.7, 10.8, 1.8, 2, z, z + 3.2, **lit(n, (1.3, 0.85, 0.40), (0.05, 0.07, 0.09)))
    for k, z in enumerate(np.arange(16.6, 55, 5.6)):                  # balconies with green
        slab(b, F, -13.4, -2.5, -3.0, 0, z, z + 0.6, CREAM, bottom=True)
        slab(b, F, -13.4, -2.5, -3.1, -2.9, z + 0.6, z + 2.4, (0.10, 0.26, 0.28), rough=0.1, coat=1.0)
        b.ball(F(-12 + (k * 3) % 8, -2.2, z + 2.2), 1.3, GREENS[k % 4], 6, bumps=0.2, pattern=21, squash=0.8)
    slab(b, F, -21, 14, -2, 19, 9.6, 11.2, CREAM, bottom=True)
    C.wall(b, (-19.6, -0.6), (12.6, -0.6), 0, 9.6, C.SHOP, V(NAVY), 5, (8, 9.6))
    C.wall(b, (-19.6, 18), (-19.6, -0.6), 0, 9.6, C.SHOP, V(NAVY), 6, (9, 9.6))
    slab(b, F, 12.6, 12.8, -0.6, 18, 0, 9.6, NAVY)
    slab(b, F, -19.6, 12.6, 17.8, 18, 0, 9.6, NAVY)
    for u in (-20, -8, 4, 13.2):
        b.lathe(F(u, -1.6, 0), [(0.55, 0), (0.55, 9.6)], WHITE, 8)
    for u in (-18, -15.5):
        leaves(b, F(u, 2, 12.6), 2.2, GREENS[1], 8)
    b.bar(F(-9, 9, 57), F(-9, 9, 61.6), 0.22, DARK, 4)
    slab(b, F, -4, 4, 6, 14, 57.6, 60.6, GREY)
    patch(b, oval(42, 11, -3, -9.5, p=7, parts=28), 0.35, V(PAVE) * 1.05, V(PAVE) * 0.8, pattern=41, id=13)
    for m, r, c in (((-13, -9, 3.6), 3.3, RED), ((-9.6, -9.6, 2.7), 2.3, GOLD)):                                   # a sculpture of rings
        way(b, bow(m, (0.9, 0.4, 0), (0, 0, 1), r, parts=14), 0.5, c, 6, rough=0.3, coat=0.7)
    patch(b, oval(10, 6, 8, -9, p=3, parts=14), 0.9, LAWN, CREAM, pattern=21)
    tree(b, 8, -9, 17, GREENS[0], "round", 0.8, 5 if n else 0)
    person(b, 0, -9, 0.4, TEAL, 0.5, 5.2)
    person(b, -4, -10.6, 0.4, ORANGE, 2.6, 5.0)
    if n:
        b.ball(F(-9, 9, 61.6), 0.5, (6, 0.4, 0.1), 6, pattern=255)
    return [(-4, -8, 25, V(WARM) * 1.0)]


def gold_tip(b, n):
    """A small tower of steps with a golden point"""
    F = spot()
    z, col = 10.0, (0.50, 0.30, 0.14)
    slab(b, F, -16.6, 16.6, 0.4, 25.6, 0, 10, V(col) * 0.7)
    C.shops(b, F, -17, 17, 0, n, 9.6, 17, 4)
    for i, (w, d0, h) in enumerate(((17, 0, 20), (12.5, 3, 11), (8, 6, 8))):
        block(b, F, -w, w, d0, 26 - d0, z, z + h, PIERS, V(col) * (1 + 0.08 * i), 3 + i, (4.3, h / round(h / 7.0)), edge=0.7, trim=V(col) * 1.4 + 0.05)
        z += h
        for e in (-1, 1):
            for d in (d0 + 1.4, 24.6 - d0):
                b.lathe(F(e * (w - 1.4), d, z), [(1.4, 0), (1.2, 2.6), (0, 5.4)], GOLD, 4, rough=0.35)
    if n:
        b.cylinder(F(0, 13, z + 0.2), 4.4, 2.2, (2.0, 1.2, 0.45), 8, pattern=255)
    C.spire(b, F, 0, 13, z + 1.4, 5.6, 11.8, GOLD, 8)
    lamp(b, -20, -8, 17, n, 2)
    lamp(b, 20, -8, 17, n, 2)
    person(b, -7, -10, 0, RED, 0.2, 5.2)
    person(b, 9, -9.6, 0, CREAM, 3.0, 5.2)
    return [(-20, -9, 20, V(WARM) * 0.9), (20, -9, 20, V(WARM) * 0.9), (0, -6, 18, V(WARM) * 0.7)]


def library(b, n):
    F = spot()
    for k in range(4):
        slab(b, F, -26 + 1.0 * k, 26 - 1.0 * k, -9 + 1.9 * k, 22, 0.9 * k, 0.9 * (k + 1), V(PAVE) * (1.0 + 0.06 * k), pattern=3)
    block(b, F, -22, 22, 3, 21, 3.6, 24, STONE, SAND, 9, (7.3, 10), edge=0.8, trim=CREAM)
    b.quad([F(-14, 2.8, 3.6), F(14, 2.8, 3.6), F(14, 2.8, 21), F(-14, 2.8, 21)], V(SAND) * 0.5)
    door(b, F, 0, 6, 11, (0.05, 0.20, 0.17), n, 3.6, 2.8)
    for u in (-9.6, 9.6):
        slab(b, F, u - 1.9, u + 1.9, 2.4, 2.8, 7, 17, **lit(n, (1.4, 0.82, 0.32), (0.10, 0.09, 0.08)))
    for u in np.linspace(-13.4, 13.4, 6):
        b.lathe(F(u, -1.2, 3.6), [(1.5, 0), (1.5, 0.6), (1.1, 1.0), (0.95, 15.6), (1.6, 16.8), (1.6, 17.4)], CREAM, 10, rough=0.6)
    slab(b, F, -15.6, 15.6, -3.0, 3, 21, 24, CREAM, bottom=True)
    nn = np.tile((0, -1.0, 0), (3, 1))
    b.add([F(-16.2, -3.2, 24), F(16.2, -3.2, 24), F(0, -3.2, 31)], nn, [(0, 1, 2)], CREAM)
    b.add([F(-12, -3.4, 24.9), F(12, -3.4, 24.9), F(0, -3.4, 29.8)], nn, [(0, 1, 2)], TEAL)
    picture(b, F, -1.5, 1.5, 25.1, 28.1, 68, TEAL, -3.6)
    for e in (-1, 1):
        P = [F(e * 16.8, -3.8, 24), F(e * 16.8, 8, 24), F(0, 8, 31.4), F(0, -3.8, 31.4)]
        b.quad(P if e > 0 else P[::-1], COPPER, pattern=3, rough=0.6)
    b.cylinder(F(0, 12, 25.6), 9.4, 6, CREAM, 16)
    for i in range(12):
        a = i * math.pi / 6
        slab(b, spot(9.5 * math.cos(a), 12 + 9.5 * math.sin(a), a + math.pi / 2), -0.9, 0.9, -0.2, 0.2, 27, 30.6, **lit(n, (1.6, 1.0, 0.42), (0.07, 0.08, 0.10)))
    b.lathe(F(0, 12, 31.6), [(9.4, 0), (10.4, 0.5), (10.4, 1.4), (9.2, 1.8), (8.6, 4.6), (6.6, 8.0), (3.6, 10.2), (1.8, 10.8), (1.7, 13), (2.1, 13.2), (0.9, 14.6), (0, 18)], COPPER, 20, rough=0.55)
    for e in (-1, 1):
        lamp(b, e * 21, -7.0, 13, n)
        slab(b, F, e * 17.6 - 1.8, e * 17.6 + 1.8, -7.6, -2.4, 0.9, 5.0, CREAM)      # two lions of stone
        pod(b, F(e * 17.6, -3.0, 6.0), F(e * 17.6, -6.4, 6.4), 1.1, SAND, 8)
        b.ball(F(e * 17.6, -6.6, 7.6), 1.25, V(SAND) * 0.8, 8, bumps=0.2)
        b.ball(F(e * 17.6, -7.5, 7.5), 0.75, V(SAND) * 1.1, 6)
        for q in (-0.7, 0.7):
            b.bar(F(e * 17.6 + q, -5.4, 5.3), F(e * 17.6 + q, -7.6, 5.2), 0.36, SAND, 5)
        tree(b, e * 27, 6, 22, GREENS[2], "tall")
    for i, (u, d, z) in enumerate(((-6, -7.8, 0.9), (-4.4, -7.4, 0.9), (5, -4.4, 2.7), (9, -10.4, 0))):
        person(b, *F(u, d, z), CLOTH[i], 1.4 * i, 4.9)
    return [(-20, -9, 20, V(WARM) * 0.9), (20, -9, 20, V(WARM) * 0.9), (0, -3, 17, V(WARM) * 0.7)]


def loft_board(b, n):
    """A loft of brick with stairs of iron, on its low neighbour a big painted picture"""
    F = spot()
    block(b, F, -28, -4, 0, 22, 10, 45, LOFT, (0.44, 0.15, 0.065), 20, (8, 8.7), edge=0.9)
    slab(b, F, -27.7, -4, 0.3, 21.7, 0, 10, V(BRICK) * 0.7)
    C.shops(b, F, -28, -4, 0, n, 9.6, 14, 3)
    C.escape(b, F, -16, 19.2, 3, 8.7, 0, 13)
    C.tank(b, F(-19, 10, 46.6), 0.68)
    block(b, F, -4, 28, 1.5, 22, 10, 22, PAINTED, (0.20, 0.32, 0.22), 7, (8, 12), edge=0.8)
    slab(b, F, -4, 27.7, 1.8, 21.7, 0, 10, V(SAGE) * 0.6)
    C.shops(b, F, -3.6, 27.6, 1.5, n, 9.6, 15.6, 5)
    slab(b, F, -0.8, 26.8, 6.2, 7.4, 26.2, 43.8, IRON, bottom=True)
    poster(b, lambda x, y, l: F(x, 6.0 - l, 27.2 + y), 26, 15.6, "bicycle", n)
    for u in (3, 9.6, 16.4, 23):
        b.bar(F(u, 7, 23), F(u, 7, 27), 0.4, IRON, 4)
        b.bar(F(u, 14, 23), F(u, 7.2, 37), 0.3, IRON, 4)
        b.bar(F(u, 6.8, 43.6), F(u, 2.8, 45), 0.18, IRON, 3)
        slab(b, F, u - 1.2, u + 1.2, 2.2, 3.2, 44.4, 45.1, bottom=True, **lit(n, (5, 3.6, 1.9), GREY))
    b.toy_car(F(12, -11.5, 0), 0.05, OCHRE)
    person(b, *F(1, -9.6, 0), TEAL, -0.5, 5.2)
    person(b, *F(-22, -9.6, 0), ORANGE, 0.9, 5.2)
    crate(b, -9, -10, 0.3, 3.4, 2.2, (0.60, 0.05, 0.03))
    return [(-16, -9, 24, WARM), (12, -8, 24, WARM)]


def green_steps(b, n):
    """White flats like stairs, on every step a garden"""
    F = spot()
    for k in range(4):
        u0, u1, z = -28 + 9 * k, 24 - 2.0 * k, 9.6 * k
        block(b, F, u0, u1, 1.6 * k, 24, z, z + 9.6, BANDS, (0.66, 0.50, 0.30), 6 + k, (7, 9.6), edge=0.9, trim=WHITE)
        r = b.rng
        for u in np.arange(u0 + 2.0, u1 - 1, 5.4):                   # plants that hang over the edge
            b.ball(F(u, 1.6 * k - 0.6, z + 9.9), 1.8, V(GREENS[r.integers(4)]) * 1.1, 6, squash=0.75, bumps=0.25, pattern=21)
        if k < 3:
            tree(b, *F(u0 + 4.2, 9, 0)[:2], 11.5, GREENS[(k + 1) % 4], ("round", "ball", "tall")[k], z + 11)
    x, y, z = F(9.5, 14, 40)
    parasol(b, x, y, 45.4, 4.4, ORANGE, CREAM, 10, 1.6)
    person(b, 5, 9, 40, RED, -1.5, 5.0)
    person(b, 13.8, 10, 40, NAVY, -1.9, 5.0)
    for h in (1.4, 2.8):
        b.bar(F(0, 5.4, 39.6 + h), F(17.6, 5.4, 39.6 + h), 0.14, IRON, 3)
    door(b, F, 10, 6, 7.4, ORANGE, n, 0, -0.1)
    slab(b, F, 4, 16, -4.4, 0, 8.4, 9.2, WHITE, bottom=True)
    patch(b, oval(52, 9, -2, -7.4, p=6, parts=26), 0.4, LAWN, PAVE, pattern=21)
    b.ribbon([(10, -12), (10, -0.2)], 4.4, PAVE, 0.7, pattern=3, shade=1.0)
    for u, c in ((-20, (GOLD, RED)), (-8, (CREAM, ORANGE)), (19.5, (RED, CREAM))):
        flowers(b, u, -8, 8, 4, 0.5, c, 10, 0.75)
    person(b, -2, -7.6, 0.5, TEAL, 0.4, 3.8)
    lamp(b, 15.4, -7, 12, n)
    return [(12, -8, 24, WARM), (-18, -6, 16, V(WARM) * 0.4)]


def palm_house(b, n):
    """A house of glass for plants from warm countries"""
    F, white = spot(), (0.62, 0.62, 0.56)
    patch(b, oval(84, 38, 0, 0, p=4, parts=34, wob=0.02), 0.4, LAWN, PAVE, pattern=21)
    t = np.linspace(0, math.pi, 9)
    for e in (-1, 1):                                                # two wings
        u0, u1 = (11, 34) if e > 0 else (-34, -11)
        slab(b, F, u0, u1, -7, 11, 0.3, 2.6, CREAM, pattern=3)
        f = lambda q, u: F(u, 2 - 9 * math.cos(q), 9 + 8 * math.sin(q))
        paint(b, [F(u0, -7, 2.6), F(u1, -7, 2.6), F(u1, -7, 9), F(u0, -7, 9)], white, (0, 8), (0, 2), id=12)
        paint(b, [F(u1, 11, 2.6), F(u0, 11, 2.6), F(u0, 11, 9), F(u1, 11, 9)], white, (0, 8), (0, 2), id=12)
        for i in range(8):
            paint(b, [f(t[i], u0), f(t[i], u1), f(t[i + 1], u1), f(t[i + 1], u0)], white, (0, 8), (0, 1), id=12, shade=1.0)
        u = u1 if e > 0 else u0
        g = lambda d, z: F(u, d, z)
        P = [g(-7, 2.6), g(11, 2.6), g(11, 9), g(-7, 9)]
        paint(b, P if e > 0 else [P[1], P[0], P[3], P[2]], white, (0, 6), (0, 2), id=12)
        for i in range(8):
            a, c = t[i], t[i + 1]
            P = [g(2 - 9 * math.cos(a), 9), g(2 - 9 * math.cos(c), 9), g(2 - 9 * math.cos(c), 9 + 8 * math.sin(c)), g(2 - 9 * math.cos(a), 9 + 8 * math.sin(a))]
            paint(b, P if e > 0 else [P[1], P[0], P[3], P[2]], white, (i, i + 1), (0, 3), id=12)
        b.bar(F(u0, 2, 17.2), F(u1, 2, 17.2), 0.35, WHITE, 5)
        for q in np.linspace(u0 + 0.3, u1 - 0.3, 4):
            way(b, [f(s, q) for s in t[:6]], 0.24, WHITE, 3)
    x, y, r, a = 0, 1, 12, np.linspace(0, 2 * math.pi, 13)              # the middle with its dome
    b.cylinder((x, y, 0.3), r + 0.3, 2.3, CREAM, 12)
    q = np.array([(1.0, 13), (0.97, 16.5), (0.86, 20), (0.66, 23), (0.36, 25.2), (0.18, 25.8)])
    for i in range(12):
        f = lambda k, s, z: (x + r * s * math.cos(a[k]), y + r * s * math.sin(a[k]), z)
        paint(b, [f(i, 1, 2.6), f(i + 1, 1, 2.6), f(i + 1, 1, 13), f(i, 1, 13)], white, (0, 2), (0, 3), id=12)
        for (s0, z0), (s1, z1) in zip(q, q[1:]):
            paint(b, [f(i, s0, z0), f(i + 1, s0, z0), f(i + 1, s1, z1), f(i, s1, z1)], white, (0, 2), (0, 1), id=12, shade=1.0)
        way(b, [f(i, 1.01, 2.6)] + [f(i, s * 1.01, z) for s, z in q], 0.26, WHITE, 3)
    b.lathe((x, y, 12.6), [(r + 0.1, 0), (r + 0.9, 0.4), (r + 0.9, 1.1), (r, 1.4)], WHITE, 12)
    b.lathe((x, y, 25.6), [(2.3, 0), (2.3, 2.2), (2.9, 2.4), (1.2, 4.0), (0.3, 4.6), (0, 7)], WHITE, 10)
    b.ball((x, y, 32.4), 0.6, GOLD, 6)
    door(b, F, 0, 5, 7.6, (0.04, 0.24, 0.17), n, 0.5, -11.1)
    b.ribbon([(0, -19), (0, -11)], 5, SANDY, 0.65, pattern=3, shade=1.0)
    for u, c in ((-22, (RED, GOLD, ORANGE)), (22, (GOLD, CREAM, RED)), (-9, (CREAM, RED)), (9, (ORANGE, CREAM))):
        flowers(b, u, -13, 13 if abs(u) > 10 else 7, 4.6, 0.6, c, 13 if abs(u) > 10 else 8, 0.85)
    for u in (-37, 37):
        b.tree(F(u, -3, 0.4), 18, GREENS[0], "palm")
    for u in (-3.8, 3.8):
        b.lathe(F(u, -14, 0.4), [(1.0, 0), (1.3, 1.6), (0, 1.5)], (0.42, 0.18, 0.09), 8)
        b.cone(F(u, -14, 1.8), 1.3, 5.4, GREENS[2], 8, pattern=21)
    person(b, 1.0, -16.5, 0.6, TEAL, 1.4, 5.0)
    person(b, -14, -17, 0.5, ORANGE, 1.9, 5.0)
    return [(0, -12, 28, V(WARM) * 0.9)]


def pond_park(b, n):
    """Low: a pond with a bridge, a boat and swans"""
    patch(b, oval(96, 38, 0, 0, p=3.4, parts=44, wob=0.03), 0.45, LAWN, V(PAVE) * 0.9, pattern=21)
    P = oval(52, 17, -9, -5, p=2.3, parts=34, wob=0.07)
    patch(b, P, 0.62, (0.03, 0.20, 0.24), SAND, 1.0, 0.4, pattern=41, id=14)
    t = np.linspace(-1, 1, 15)
    b.ribbon([(46 * s, 9.5 + 2.4 * math.sin(3.2 * s)) for s in t], 4.4, SANDY, 0.66, pattern=3, shade=1.0, rough=0.9)
    b.ribbon([(23 + 1.5 * math.sin(3 * s), -9 + 9.5 * s) for s in np.linspace(-1, 1.85, 9)], 3.8, SANDY, 0.72, pattern=3, shade=1.0, rough=0.9)
    arc = lambda s, d, z: (3.5 + 11.5 * s, -5.5 + 4.0 * s + d, 0.7 + 4.8 * (1 - s * s) + z)
    s = np.linspace(-1, 1, 13)
    skin(b, [[arc(q, d, 0) for q in s] for d in (-2.2, 2.2)], lambda i, j: np.where((j % 2 == 0)[..., None], V(WOOD) * 1.3, V(WOOD)), shade=1.0)
    for d in (-2.2, 2.2):
        skin(b, [[arc(q, d, -1.0) for q in s], [arc(q, d, 0.1) for q in s]], RED, rough=0.5)
        way(b, [arc(q, d, 2.6) for q in s], 0.24, RED, 4, rough=0.5)
        for q in s[::2]:
            b.bar(arc(q, d, -0.6), arc(q, d, 2.9), 0.2, RED, 4)
    skin(b, [[arc(q, d, -1.0) for q in s] for d in (2.2, -2.2)], V(WOOD) * 0.5)
    person(b, *arc(-0.1, 0, 0), GOLD, -1.6, 4.8)
    for x, y, e in ((-20, -8, 0.3), (-14, -6, 0.1), (-26, -3.6, -0.4)):   # swans
        F = spot(x, y, e, 0.6)
        pod(b, F(-1.5, 0, 0.5), F(1.2, 0, 0.6), 0.75, WHITE, 8)
        pod(b, F(-2.1, 0, 1.2), F(-0.4, 0, 0.7), 0.4, WHITE, 5)
        way(b, [F(0.9, 0, 0.7), F(1.5, 0, 1.4), F(1.2, 0, 2.2), F(1.5, 0, 2.6)], 0.2, WHITE, 5)
        pod(b, F(1.3, 0, 2.6), F(2.2, 0, 2.4), 0.2, ORANGE, 4)
    F = spot(-9, -9, 0.15, 0.7)                                       # a rowing boat
    skin(b, [[F(5 * u, -1.6 * (1 - abs(u) ** 2.4) * k, z) for u in np.linspace(-1, 1, 9)] for k, z in ((0.7, 0), (1, 1.3))], ORANGE, rough=0.4)
    skin(b, [[F(5 * u, 1.6 * (1 - abs(u) ** 2.4) * k, z) for u in np.linspace(1, -1, 9)] for k, z in ((0.7, 0), (1, 1.3))], ORANGE, rough=0.4)
    skin(b, [[F(5 * u, e * 1.6 * (1 - abs(u) ** 2.4), 0.8) for u in np.linspace(-1, 1, 9)] for e in (-1, 1)], WOOD)
    person(b, *F(-0.6, 0, 0.6), TEAL, 0, 3.8)
    b.bar(F(0.2, -0.8, 1.9), F(-1.0, -4.4, 0.1), 0.14, WOOD, 3)
    tree(b, -40, 6, 21, GREENS[1], "low", 0.4, 6 if n else 0)
    tree(b, 34, 13, 22, GREENS[0], "round", 0.4)
    tree(b, 40, -4, 15, (0.50, 0.24, 0.02), "round", 0.4)
    tree(b, -18, 14.5, 17, GREENS[2], "tall", 0.4)
    for i in range(9):                                               # reeds and stones on the shore
        q = P[(i * 11 + 3) % 34] * (1.03, 1.05) + (0.3, 0.2)
        if i % 3:
            for k in range(3):
                pod(b, (q[0] + 0.5 * k, q[1], 0.5), (q[0] + 0.8 * k - 0.4, q[1] + 0.2, 4.4 + k * 0.5), 0.26, GREENS[k], 4, pattern=21)
        else:
            b.ball((q[0], q[1], 0.7), 1.1, (0.36, 0.34, 0.30), 6, squash=0.7, bumps=0.3, pattern=22)
    C.bench(b, -5, 13.0, -math.pi / 2)
    person(b, -6.6, 12.6, 1.2, RED, -math.pi / 2, 4.4)
    person(b, 11, 9.8, 0.6, NAVY, 0.1, 5.0)
    lamp(b, 9.5, 13.4, 14, n)
    lamp(b, -30, 9, 14, n)
    flowers(b, 32, -12, 12, 5, 0.6, (RED, GOLD, CREAM), 13, 0.8)
    return [(9.5, 11, 22, WARM), (-30, 7, 22, WARM)]


def playground(b, n):
    """Low: a slide, swings, a net to climb, a box of sand"""
    patch(b, oval(82, 36, p=4.5, parts=38, wob=0.02), 0.4, LAWN, PAVE, pattern=21)
    patch(b, oval(60, 24, 0, -2, p=2.8, parts=30, wob=0.05), 0.58, SANDY, V(WOOD) * 1.4, 0.8, 0.3)
    F = spot(-15, 1, 0.1, 0.5)                                        # tower and slide
    for u in (-3, 3):
        for d in (-3, 3):
            b.bar(F(u, d, 0), F(u, d, 13.4), 0.42, NAVY, 6)
    slab(b, F, -3.4, 3.4, -3.4, 3.4, 7.2, 7.8, GOLD, bottom=True)
    for d in (-3.2, 3.2):
        slab(b, F, -3, 3, d - 0.15, d + 0.15, 8.2, 10, TEAL, bottom=True)
    b.lathe(F(0, 0, 13.2), [(5.6, 0), (0, 5.2)], RED, 4, smooth=False, turn=math.pi / 4 + 0.1)
    prof = [(3.2, 7.8), (4.6, 7.4), (9, 3.6), (12, 1.5), (14, 1.1)]
    skin(b, [[F(u, d, z) for u, z in prof] for d in (-1.5, 1.5)], ORANGE, rough=0.25, shade=1.0)
    for d in (-1.5, 1.5):
        skin(b, [[F(u, d, z - 0.3) for u, z in prof], [F(u, d, z + 1.0) for u, z in prof]], RED, rough=0.3)
    b.bar(F(9, 0, 0), F(9, 0, 3.6), 0.3, NAVY, 5)
    for d in (-1.2, 1.2):
        b.bar(F(-6.4, d, 0), F(-3.3, d, 8), 0.22, GREY, 4)
    for q in np.linspace(0.12, 0.9, 6):
        b.bar(F(-6.4 + 3.1 * q, -1.2, 8 * q), F(-6.4 + 3.1 * q, 1.2, 8 * q), 0.16, GREY, 3)
    person(b, *F(0, 0, 7.8), GOLD, 0, 3.6)
    person(b, *F(8.2, 0, 4.0), TEAL, 0, 3.2)
    F = spot(12, 5, -0.05, 0.5)                                       # swings
    for u in (-8, 8):
        for d in (-3, 3):
            b.bar(F(u, d, 0), F(u * 0.96, 0, 12), 0.34, RED, 5)
    b.bar(F(-8, 0, 12), F(8, 0, 12), 0.36, RED, 6)
    for u, sw, c in ((-4.4, 3.4, NAVY), (0, -2.8, None), (4.4, 0.4, ORANGE)):
        for e in (-0.9, 0.9):
            b.bar(F(u + e, 0, 12), F(u + e, sw, 3.4 + abs(sw) * 0.25), 0.07, IRON, 3)
        slab(b, F, u - 1.2, u + 1.2, sw - 0.5, sw + 0.5, 3.2 + abs(sw) * 0.25, 3.5 + abs(sw) * 0.25, GOLD, bottom=True)
        if c is not None:
            person(b, *F(u, sw, 2.8 + abs(sw) * 0.25), c, -math.pi / 2, 3.6)
    m = (13, -7.5, 0.5)                                              # half a ball of ropes
    for a in np.linspace(0, math.pi, 6)[:-1]:
        way(b, bow(m, (math.cos(a), math.sin(a), 0), (0, 0, 1), 5.4, 0, math.pi, 8), 0.16, TEAL, 3)
    for e in (0.45, 0.95):
        way(b, bow((m[0], m[1], 0.5 + 5.4 * math.sin(e)), (1, 0, 0), (0, 1, 0), 5.4 * math.cos(e), parts=10), 0.14, ORANGE, 3)
    person(b, 13, -7.5, 5.8, RED, -1.5, 3.4)
    b.bar((-4.6, -9.5, 2.7), (5.0, -9.9, 1.3), 0.35, TEAL, 5)           # a seesaw
    b.cone((0.2, -9.7, 0.5), 1.1, 1.8, NAVY, 6)
    person(b, -4.0, -9.5, 2.3, ORANGE, 0, 3.3)
    person(b, 4.4, -9.9, 1.0, CREAM, math.pi, 3.3)
    patch(b, oval(10, 8, -25, -7, p=6, parts=16), 1.0, (0.70, 0.52, 0.28), WOOD, 0.8, 0.4)
    b.cone((-25.5, -6.5, 1.0), 1.6, 1.7, (0.70, 0.52, 0.28), 8)
    b.cylinder((-23, -8, 1.0), 0.45, 0.9, RED, 8, r2=0.6)
    person(b, -27.4, -8.6, 1.0, RED, 0.5, 3.2)
    C.bench(b, 32, -4, math.pi)
    person(b, 32, -2.4, 1.2, TEAL, math.pi, 4.5)
    tree(b, -34, 7, 20, GREENS[3], "low", 0.4, 6 if n else 0)
    tree(b, 33, 9, 17, (0.52, 0.22, 0.02), "round", 0.4)
    fence(b, (-36, 15.4), (36, 15.4), 4.0, 3.2, GOLD, 0.2)
    lamp(b, 26, 12, 15, n)
    lamp(b, -5, 12.5, 15, n)
    return [(26, 9, 22, WARM), (-5, 8, 22, WARM)]


def ball_court(b, n):
    """Low: a painted court between nets of wire"""
    patch(b, oval(66, 35, 0, 0.4, p=14, parts=36), 0.4, (0.03, 0.17, 0.24), V(PAVE), rough=0.8)
    for e in (-1, 1):
        patch(b, oval(13, 11, e * 21.5, -1, p=16, parts=20), 0.56, (0.62, 0.20, 0.04), z0=0.4)
        b.ribbon(oval(20, 25, e * 27.5, -1, p=2, parts=36)[(np.arange(9, 28) if e > 0 else np.r_[27:36, 0:10])], 0.5, WHITE, 0.62, shade=1.0)
    b.ribbon(np.vstack([oval(9, 9, 0, -1, p=2, parts=22), oval(9, 9, 0, -1, p=2, parts=22)[:1]]), 0.5, WHITE, 0.62, shade=1.0)
    for p, q in (((-28, -14), (28, -14)), ((-28, 12), (28, 12)), ((-28, -14), (-28, 12)), ((28, -14), (28, 12)), ((0, -14), (0, 12))):
        b.ribbon([p, q], 0.5, WHITE, 0.60, shade=1.0)
    for e in (-1, 1):                                                # the baskets
        F = spot(e * 28.6, -1, -e * math.pi / 2, 0.4)
        way(b, [F(0, 0, 0), F(0, 0, 10), F(0, -2.8, 12.4)], 0.42, IRON, 6)
        slab(b, F, -3.4, 3.4, -3.1, -2.8, 10.4, 15.2, WHITE, bottom=True, rough=0.4)
        slab(b, F, -1.3, 1.3, -3.2, -3.05, 11.4, 13.4, RED)
        way(b, bow(F(0, -4.5, 11.2), V(F(1, 0, 0)) - V(F(0, 0, 0)), V(F(0, 1, 0)) - V(F(0, 0, 0)), 1.3, parts=10), 0.17, ORANGE, 4)
        b.lathe(F(0, -4.5, 9.3), [(0.7, 0), (1.25, 1.9)], WHITE, 8)
    for x in np.linspace(-32, 32, 9):
        b.bar((x, 17, 0.3), (x, 17, 12.4), 0.24, (0.05, 0.22, 0.14), 4)
    for z in (0.8, 3.7, 6.6, 9.5, 12.2):
        b.bar((-32, 17, z), (32, 17, z), 0.13, (0.05, 0.22, 0.14), 3)
    for i in range(16):                                              # the wire, wide apart
        x = -32 + 4 * i
        b.bar((x, 17, 0.6), (x + 4, 17, 12.2), 0.055, (0.30, 0.34, 0.33), 3)
        b.bar((x + 4, 17, 0.6), (x, 17, 12.2), 0.055, (0.30, 0.34, 0.33), 3)
    for x, y, c, t, h in ((-20, -3, RED, 0.2, 5.8), (-17, 3, NAVY, 2.8, 5.6), (-9, -7, RED, 2.6, 5.4), (4, 4, NAVY, 3.0, 5.8), (9, -4, RED, 3.2, 5.6), (15, 6, NAVY, 3.4, 5.4)):
        person(b, x, y, 0.45, c, t, h)
    b.bar((-20.4, -2.6, 4.2), (-21.6, -2.2, 6.8), 0.28, (0.50, 0.29, 0.19), 4)
    b.ball((-22.0, -2.0, 7.8), 0.85, (0.80, 0.28, 0.03), 10, rough=0.6)
    for e in (-1, 1):
        b.bar((e * 32.4, 15, 0.3), (e * 32.4, 15, 21), 0.36, IRON, 5)
        slab(b, spot(e * 31.4, 14.4, e * 0.5), -2.6, 2.6, -0.4, 0.4, 19.6, 21.8, **lit(n, (7, 5.4, 3.4), CREAM), bottom=True)
    C.bench(b, -8, 14.6, -math.pi / 2)
    person(b, -9.4, 14, 1.2, GOLD, -math.pi / 2, 4.6)
    person(b, -6.4, 14, 1.2, TEAL, -math.pi / 2, 4.6)
    tree(b, 20, 18.6, 17, GREENS[0], "tall")
    return [(-18, 0, 26, (1.0, 0.80, 0.52)), (18, 0, 26, (1.0, 0.80, 0.52))]


def rose_garden(b, n):
    """Low: hedges in a pattern around a pavilion with a green dome"""
    patch(b, oval(78, 38, p=5, parts=38, wob=0.01), 0.45, LAWN, PAVE, pattern=21)
    b.ribbon([(-38, -4), (38, -4)], 5, SANDY, 0.66, pattern=3, shade=1.0)
    b.ribbon([(0, -18.4), (0, 4)], 5, SANDY, 0.72, pattern=3, shade=1.0)
    patch(b, oval(20, 20, 0, 5, p=2, parts=20), 0.95, PAVE, CREAM, pattern=41, id=13)
    b.cylinder((0, 5, 1), 7.6, 1.1, CREAM, 8, turn=0.39)
    for i in range(8):
        a = (i + 0.5) * math.pi / 4
        b.lathe((6.6 * math.cos(a), 5 + 6.6 * math.sin(a), 2.1), [(0.62, 0), (0.45, 0.6), (0.42, 9.6), (0.75, 10.4)], WHITE, 6)
    b.lathe((0, 5, 12.4), [(7.4, 0), (8.6, 0.4), (8.6, 1.4), (7.4, 1.8), (6.6, 4.4), (4.6, 6.8), (1.8, 8.2), (1.0, 9.0), (0, 11)], COPPER, 16, rough=0.55)
    b.lathe((0, 5, 12.5), [(0, 0), (7.4, 0.01)], WOOD, 12)
    b.ball((0, 5, 11.2), 0.9, n=8, **lit(n, (6, 4, 1.7), CREAM))
    person(b, -2.4, 3.0, 2.1, NAVY, -1.2, 5.2)
    person(b, 0.2, 2.6, 2.1, RED, -1.9, 5.0)
    for e in (-1, 1):
        for y0, y1 in ((-15.5, -8), (0.5, 14)):
            x0, x1 = sorted((e * 13, e * 32))
            for q in (y0, y1 - 1.6):
                hedge(b, x0, x1, q, q + 1.6, 2.6, 0.4)
            for q in (x0, x1 - 1.6):
                slab(b, spot(), q, q + 1.6, y0, y1, 0.4, 3.2, V(GREENS[2]) * 1.1, pattern=21)
            m = (y0 + y1) / 2
            flowers(b, e * 22.5, m, 14, (y1 - y0) - 4.5, 0.8, ((RED, CREAM), (GOLD, ORANGE))[(e > 0) ^ (y0 > 0)], 14, 0.88)
        for y in (-12, 8):
            b.lathe((e * 7.4, y, 0.4), [(1.3, 0), (1.7, 2.2), (0, 2.1)], (0.42, 0.18, 0.09), 8)
            if y < 0:
                b.cone((e * 7.4, y, 2.4), 1.7, 8.0, GREENS[2], 8, pattern=21)
        tree(b, e * 34.6, 13 if e < 0 else -11, 17 if e < 0 else 13, GREENS[(e + 2) % 4], "ball", 0.4)
        lamp(b, e * 9.4, -7.6, 12, n)
        C.bench(b, e * 20, -1.6, -math.pi / 2)
    person(b, 21, -1.9, 1.2, OCHRE, -math.pi / 2, 4.5)
    person(b, -15, -4.4, 0.7, TEAL, 0.3, 5.2)
    return [(-9.4, -8, 20, V(WARM) * 0.9), (9.4, -8, 20, V(WARM) * 0.9), (0, 4, 13, V(WARM) * 0.6)]


def tram(b, n):
    """Low: an old tram at its stop"""
    patch(b, oval(84, 13, 0, -4, p=14, parts=24), 0.3, (0.27, 0.25, 0.23), V(PAVE) * 0.8, pattern=41, id=13)
    for d in (-6.4, -1.8):
        b.bar((-41.5, d, 0.4), (41.5, d, 0.4), 0.28, (0.55, 0.52, 0.48), 4, metal=0.7, rough=0.3)
    patch(b, oval(78, 10, 0, 8.4, p=12, parts=24), 1.2, PAVE, V(PAVE) * 1.15, pattern=41, id=13)
    for k, u0 in enumerate((-31, 1.2)):
        L, W, m = 14.6, 3.4, u0 + 14.6
        for e in (0, 1):
            g = spot(m, -4.1, math.pi * e, 1.5)
            picture(b, g, -L, L, 0, 9.6, 5, (0.03, 0.26, 0.27), -W, (0, 7), (0, 1))
            slab(b, g, -L + 1, L - 1, -W + 0.2, -W + 1.2, -1.0, 0.2, DARK)
            for u in (-9, -5.6, 5.6, 9):
                disc(b, V(g(u, -W + 0.05, -0.2)), V(g(0, -1, 0)) - V(g(0, 0, 0)), 1.15, (0.10, 0.09, 0.08), 10)
        g = spot(m, -4.1, 0, 1.5)
        P = [[g(u, d, z) for u in (-L - 0.6, L + 0.6)] for d, z in ((-3.8, 9.6), (-2.9, 10.8), (0, 11.4), (2.9, 10.8), (3.8, 9.6))]
        skin(b, P, CREAM, rough=0.4)
        for e in (-1, 1):
            nn = (e, 0, 0)
            b.add([g(e * L, -W, 0), g(e * L, W, 0), g(e * L, W, 9.6), g(e * L, 0, 11.4), g(e * L, -W, 9.6)], np.tile(nn, (5, 1)), [(0, 1, 2), (0, 2, 3), (0, 3, 4)], CREAM if (k, e) in ((0, -1), (1, 1)) else DARK, rough=0.35)
        if k:
            Q = lambda d, z: g(L + 0.12, d, z)
            b.quad([Q(-2.8, 4.6), Q(2.8, 4.6), Q(2.8, 8.8), Q(-2.8, 8.8)], **lit(n, (1.1, 0.72, 0.34), DARK))
            disc(b, Q(0, 2.4), (1, 0, 0), 1.0, parts=10, **lit(n, (5, 4, 2.5), GOLD))
        slab(b, g, -9, 9, -1.3, 1.3, 11.2, 12.2, TEAL)
    way(b, [(12, -4, 13.6), (15.5, -4, 16.4), (13.4, -4, 19.5)], 0.18, IRON, 4)
    b.bar((13.4, -6, 19.5), (13.4, -2, 19.5), 0.2, IRON, 4)
    b.bar((-41, -4, 19.7), (41, -4, 19.7), 0.09, DARK, 3)
    for x in (-36, 36):
        b.lathe((x, 4.6, 1), [(0.9, 0), (0.8, 1), (0.42, 1.6), (0.36, 20.4)], IRON, 6)
        b.bar((x, 4.6, 20.6), (x, -5, 20.6), 0.24, IRON, 4)
        b.ball((x, 4.6, 21.8), 1.0, n=8, **lit(n, (7, 4.5, 2.0), CREAM))
        b.bar((x, -4, 20.6), (x, -4, 19.7), 0.12, IRON, 3)
    for i, u in enumerate((-26, -20, -6, 4, 10, 25)):
        person(b, u, 7.4 + 0.9 * (i % 3), 1.3, CLOTH[i % 6], -1.5 + 0.3 * i, 5.0 + 0.3 * (i % 2))
    person(b, 35.5, -9.0, 0.3, RED, 2.5, 5.2)
    return [(-36, 0, 22, WARM), (36, 0, 22, WARM)]


def building_site(b, n):
    F, beton, yellow = spot(), (0.40, 0.39, 0.36), (0.80, 0.42, 0.03)
    patch(b, oval(78, 38, 0, 0, p=3.5, parts=34, wob=0.03), 0.35, (0.38, 0.26, 0.14), None)
    for k in range(4):                                               # floors that are done
        slab(b, F, -30, 2, -3, 16, 10.4 * k + 0.2, 10.4 * k + 1.5, V(beton) * (1 + 0.05 * k), bottom=True, pattern=3)
        if k < 3:
            for u in (-28.5, -18, -9, 0.5):
                for d in (-1.6, 14.4):
                    slab(b, F, u - 0.9, u + 0.9, d - 0.9, d + 0.9, 10.4 * k + 1.5, 10.4 * k + 10.6, beton, pattern=3)
            if k < 2:
                C.wall(b, (-18, 5), (0.5, 5), 10.4 * k + 1.5, 10.4 * k + 10.6, LOFT, (0.48, 0.18, 0.08), k, (8, 9))
                if n:
                    b.ball(F(-23, 4, 10.4 * k + 9.4), 0.7, (6, 4.4, 2.2), 6, pattern=255)
        else:
            for u in np.arange(-28.5, 1, 3.2):
                for d in (-1.6, 14.4):
                    b.bar(F(u, d, 32), F(u, d, 35.5), 0.13, (0.36, 0.13, 0.05), 3)
    for u in np.linspace(-31, -12, 4):                               # a scaffold
        for d in (-6.4, -3.6):
            b.bar(F(u, d, 0.2), F(u, d, 27), 0.2, GREY, 4)
    for z in (8.4, 17, 25):
        slab(b, F, -31.6, -11.4, -6.4, -3.6, z, z + 0.4, (0.46, 0.27, 0.10), bottom=True, pattern=3)
        b.bar(F(-31, -6.4, z + 2.6), F(-12, -6.4, z + 2.6), 0.16, yellow, 3)
    for z, e in ((0.4, 1), (8.8, -1), (17.4, 1)):
        b.bar(F(-21.5 - 9.5 * e, -6.5, z), F(-21.5 + 9.5 * e, -6.5, z + 7.8), 0.15, GREY, 3)
    x, y, top, r = 16.0, 8.0, 47.4, 1.5                                # the crane
    slab(b, F, x - 4, x + 4, y - 4, y + 4, 0, 2.2, beton)
    for i in range(10):
        z0, z1 = 2.2 + (top - 2.2) * i / 10, 2.2 + (top - 2.2) * (i + 1) / 10
        for k, (p, q) in enumerate((((-r, -r), (r, -r)), ((r, -r), (r, r)), ((r, r), (-r, r)), ((-r, r), (-r, -r)))):
            b.bar(F(x + p[0], y + p[1], z0), F(x + p[0], y + p[1], z1), 0.26, yellow, 4)
            a, c = (p, q) if i % 2 else (q, p)
            b.bar(F(x + a[0], y + a[1], z0), F(x + c[0], y + c[1], z1), 0.16, yellow, 3)
    slab(b, F, x - 2.2, x + 2.2, y - 2.2, y + 2.2, top, top + 1.2, DARK, bottom=True)
    slab(b, F, x - 4.6, x - 1.8, y - 3.6, y - 1.0, top + 0.6, top + 4.2, WHITE, bottom=True)
    b.quad([F(x - 4.3, y - 3.7, top + 1.8), F(x - 2.1, y - 3.7, top + 1.8), F(x - 2.1, y - 3.7, top + 3.9), F(x - 4.3, y - 3.7, top + 3.9)], DARK, rough=0.08, coat=1.0)
    b.bar(F(x, y, top + 1), F(x, y, 57.4), 0.5, yellow, 5)
    J = lambda u, d, z: F(x + u, y + d, top + 4.4 + z)
    for i in range(12):                                              # its long arm
        u0, u1 = -50 * i / 12, -50 * (i + 1) / 12
        for d, z in ((-1, 0), (1, 0), (0, 1.9)):
            b.bar(J(u0, d, z), J(u1, d, z), 0.2, yellow, 3)
        for d in (-1, 1):
            b.bar(J(u0, d, 0), J((u0 + u1) / 2, 0, 1.9), 0.12, yellow, 3)
            b.bar(J((u0 + u1) / 2, 0, 1.9), J(u1, d, 0), 0.12, yellow, 3)
    for d in (-1, 1):
        b.bar(J(0, d, 0), J(17, d, 0), 0.3, yellow, 4)
    slab(b, F, x + 12, x + 17, y - 1.6, y + 1.6, top + 1.4, top + 5.0, beton, bottom=True)
    b.bar(F(x, y, 57.3), J(-34, 0, 1.9), 0.12, IRON, 3)
    b.bar(F(x, y, 57.3), J(15, 0, 0), 0.12, IRON, 3)
    b.bar(J(-31, 0, 0), J(-31, 0, -12), 0.09, IRON, 3)
    for e in (-3, 3):
        b.bar(J(-31, 0, -12), J(-31 + e, 0, -15.4), 0.09, IRON, 3)
    slab(b, F, x - 35, x - 27, y - 1, y + 1, top - 12.2, top - 11.0, (0.52, 0.17, 0.05), bottom=True)
    G = spot(24, -7, 0.35, 0.3)                                       # a digger
    for d in (-2.2, 2.2):
        slab(b, G, -3.6, 3.6, d - 0.8, d + 0.8, 0, 1.7, DARK, rough=0.8)
    slab(b, G, -3.4, 2.4, -2.4, 2.4, 1.9, 4.6, yellow, rough=0.35, bottom=True, coat=0.4)
    slab(b, G, -0.6, 2.2, -2.2, 0.2, 4.6, 7.8, DARK, rough=0.1, coat=1.0)
    slab(b, G, -0.8, 2.4, -2.4, 0.4, 7.8, 8.3, yellow)
    way(b, [G(2.0, 1.2, 3.6), G(6.0, 1.2, 9.4), G(10.0, 1.2, 6.0), G(9.4, 1.2, 2.6)], 0.5, yellow, 5, rough=0.35)
    b.box(G(9.0, 1.2, 1.0), (2.2, 2.4, 2.0), IRON, 0.35, taper=1.25, bottom=True)
    b.ball(F(33, -4.6, 0.2), 4.2, (0.42, 0.28, 0.14), 10, squash=0.75, bumps=0.2, pattern=22)
    for i in range(7):                                               # boards around it, a gap to look in
        if i == 4:
            continue
        g = spot(-31.5 + 9.2 * i, -15.6 + 0.4 * (i % 2), 0.03 * (-1) ** i, 0.2)
        paint(b, [g(-4.4, 0, 0.5), g(4.4, 0, 0.5), g(4.4, 0, 6.6), g(-4.4, 0, 6.6)], (V(TEAL) * 1.1, ORANGE)[i % 2], (0, 4), (0, 1), id=6)
        slab(b, g, -4.5, 4.5, 0.05, 0.35, 0.4, 6.8, WOOD)
        b.bar(g(-4.5, 0.5, 0), g(-4.5, 0.5, 7.2), 0.25, WOOD, 4)
    for x_, y_, z, c, t in ((5.5, -13.0, 0.3, ORANGE, -1.2), (8.0, -9.0, 0.3, NAVY, 0.5), (-24, -5, 17.4, ORANGE, -1.5), (-8, 0, 32.7, RED, -1.6)):
        person(b, x_, y_, z, c, t, 5.4)
        b.lathe((x_, y_, z + 4.9), [(0.8, 0), (0.62, 0.35), (0, 0.85)], GOLD, 8)
    for k in range(6):
        slab(b, spot(10 + 0.2 * (k % 2), -1.5, 0.1, 0.35 + 0.7 * (k // 2)), -3.4, 3.4, -1.6 + 1.7 * (k % 2), -0.1 + 1.7 * (k % 2), 0, 0.6, (0.50, 0.30, 0.12), pattern=3)
    if n:
        b.ball(F(x, y, 57.6), 0.6, (6, 0.4, 0.1), 6, pattern=255)
        b.ball(J(-50, 0, 0.8), 0.6, (6, 0.4, 0.1), 6, pattern=255)
        b.bar((21, -13, 0), (21, -13, 13), 0.3, IRON, 5)
        slab(b, spot(21, -13, 2.6), -1.6, 1.6, -0.4, 0.4, 12, 14, (7, 5.4, 3.4), bottom=True, pattern=255)
    return [(8, -8, 26, (1.1, 0.80, 0.46)), (-20, -8, 18, V(WARM) * 0.7)]

# all
ROW0 = [hydrant, post_box, tub, bench0, pigeons, bollards, road_works, crates, meters, small_lamp, menu_board, bin_, news_box, play_things, suitcase, trough]
ROW1 = [park_corner, food_truck, bus_stop, little_fountain, parked_cars, flower_stall, rider, cafe_corner, news_kiosk, red_bus, lamp_and_bench, scooters, metro, ice_cart, dog_walk, ad_column, fruit_stall, balloons, street_clock, delivery_van, green_giraffe, musicians, chess_corner]
ROW2 = [brownstones, pond_park, corner_cafe, building_site, grand_hotel, playground, old_gables, slim_tower, palm_house, fire_house, ball_court, cinema, gold_tip, rose_garden, library, loft_board, tram, green_steps]


FRONT = {green_giraffe: 0.55, rider: 0.2, pigeons: 0.4}               # these get more light from the front at night (all of row 0 gets some)


def shine(b, lamps):
    """At night: what the lamps of a piece do to its own walls, trees and people"""
    for a in b.v:
        if a["stuff"][0, 2] == 255:
            continue
        p, add = a["pos"][:, :3].astype(np.float32) / 32767 * b.extent, 0
        for x, y, r, col in lamps:
            z = min(r * 0.42, 14)
            add = add + np.exp(-((p - (x, y, z)) ** 2).sum(1) / (0.8 * r) ** 2)[:, None] * np.asarray(col) * 0.5
        a["light"][:, :3] += np.asarray(add, np.float16)


def front_light(b, k):
    """At night: a soft warm light from the front and from above, so that a thing does not sink into the dark"""
    for a in b.v:
        if a["stuff"][0, 2] != 255:
            m = a["normal"][:, :3].astype(np.float32) / 127
            a["light"][:, :3] += np.asarray((0.35 + 0.65 * np.clip(0.35 * m[:, 2] - 0.85 * m[:, 1], 0, 1))[:, None] * V(WARM) * (k + 1.4 * (0 < a["stuff"][0, 1] < 200 and a["stuff"][0, 2] == 0)), np.float16)      # dark bronze needs more


def pieces(night=False):
    sky, ground = ((0.062, 0.080, 0.130), (0.13, 0.085, 0.045)) if night else ((0.46, 0.53, 0.63), (0.32, 0.25, 0.18))
    out = []
    for ring, row in enumerate((ROW0, ROW1, ROW2)):
        for k, make in enumerate(row):
            up, low = ((1.0, 1.0), (1.25, 1.8))[ring > 0] if not night else ((2.0, 2.2), (1.3, 1.4))[ring > 0]             # half of them look away from the sun: the bright square lights them, as in place_city
            b = Builder(120, V(sky) * up, V(ground) * low, 100 * ring + k + 5)
            lamps = [(x, y, float(r), tuple(float(q) for q in c)) for x, y, r, c in (make(b, night) or [])] if night else (make(b, night), [])[1]
            if lamps:
                shine(b, lamps)
            if night and (ring == 0 or make in FRONT):
                front_light(b, FRONT.get(make, 0.5))
            out.append(dict(name=make.__name__.strip("_"), ring=ring, b=b, lamps=lamps))
    return out
