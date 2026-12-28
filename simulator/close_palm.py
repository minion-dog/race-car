"""PALM CITY: what stands between the paper and the hotels. Row 0 small things at the edge, row 1 stands, cars and little gardens, row 2 whole houses, pools and courts.
Every piece stands around 0, 0 and looks to -y (there lies the paper). The shapes and colours are those of place_palm.py"""
import math

import numpy as np

import place_beach as B
import place_city as C
import place_palm as P
from build3d import Builder

CORAL, MINT, CREAM, YELLOW, AQUA, WHITE, PEACH, BLUE = P.CORAL, P.MINT, P.CREAM, P.YELLOW, P.AQUA, P.WHITE, P.PEACH, P.BLUE
RED, TEAL, NAVY, ORANGE, GOLD, DARK, STEEL, WOOD, SAND = P.RED, P.TEAL, P.NAVY, P.ORANGE, P.GOLD, P.DARK, P.STEEL, P.WOOD, P.SAND
STONE, LAWN, TILE = (0.60, 0.54, 0.44), (0.13, 0.24, 0.045), (0.66, 0.60, 0.50)
free = P.free
DOWN = -math.pi / 2                                                    # the way to the paper


def at(u, d, z):
    return (u, d, z)


def disc(b, p, n, r, *a, **k):
    n = np.asarray(n, float)
    C.disc(b, p, n / np.linalg.norm(n), r, *a, **k)


def slab(b, *a, **k):
    P.slab(b, at, *a, **k)


def pad(b, w, d, z, color, edge=STONE, r=4, wave=0.0, y=0.0, **k):
    """The ground of a piece: a low plate with round corners (or a waving edge) and a stone rim"""
    if wave:
        t = np.linspace(0, 2 * math.pi, 33)[:-1]
        f = 1 + wave * (np.sin(3 * t + 1) + 0.6 * np.sin(5 * t + 2))
        q = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.6, np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 0.6
        Q = np.stack([w / 2 * q[0] * f / (1 + wave), d / 2 * q[1] * f / (1 + wave) + y], 1)
    else:
        Q = P.outline(-w / 2, w / 2, y - d / 2, y + d / 2, (r,) * 4, 4)
    if edge is not None:
        P.prism(b, at, Q, 0, z, edge, shade=0.9)
        Q = P.grown(Q, -0.9)
        z += 0.03
        P.top(b, at, Q, z, color, **dict(dict(pattern=3, rough=0.9), **k))
    else:
        P.prism(b, at, Q, 0, z, color, **dict(dict(pattern=3, rough=0.95), **k))
    return Q


def leash(b, a, e, sag, r, color, n=6):
    a, e = np.asarray(a, float), np.asarray(e, float)
    q = [a + (e - a) * t - (0, 0, 4 * sag * t * (1 - t)) for t in np.linspace(0, 1, n + 1)]
    for u, v in zip(q, q[1:]):
        b.bar(u, v, r, color, 4)


def board(b, p, turn, long, one, two, lean=0.16):
    """A board to ride waves, upright"""
    c, s = math.cos(turn), math.sin(turn)
    V, W = np.array((-s, c, 0)), np.array((-c * math.sin(lean), -s * math.sin(lean), math.cos(lean)))
    paint = lambda x, t: np.where(((np.abs(x) < 0.35) & (t > -0.45) | (t < -0.60))[..., None], np.array(two), np.array(one))
    B.egg(b, np.asarray(p) + W * long * 0.47, V * long * 0.135, np.cross(V, W) * long * 0.022, W * long / 2, paint, 11, 12, sharp=True, rough=0.2, coat=0.9, shade=1.0)


def seller(b, x, y, z, shirt, skin):
    """Somebody behind a counter: only what is seen above it"""
    b.lathe((x, y, z), [(0.75, 0), (0.85, 1.5), (0.25, 2.3)], shirt, 7, squash=0.7)
    b.ball((x, y, z + 2.9), 0.62, skin, 8)
    b.lathe((x, y, z + 3.2), [(0.66, 0), (0.70, 0.8), (0, 0.9)], WHITE, 8)
    for e in (-1, 1):
        b.bar((x + e * 0.8, y, z + 1.6), (x + e * 0.95, y - 0.8, z + 0.5), 0.24, skin, 4)


def shop_inside(b, x0, x1, y, z0, z1, goods):
    """What one sees through the open side of a stand: a bright room, a frame, two shelves full of things"""
    slab(b, x0 - 0.5, x1 + 0.5, y, y + 0.4, z0 - 0.3, z1 + 0.5, WHITE, shade=1.3)
    b.quad([(x0, y - 0.05, z0), (x1, y - 0.05, z0), (x1, y - 0.05, z1), (x0, y - 0.05, z1)], (0.98, 0.70, 0.38), pattern=255)      # lit from inside
    h, n = z1 - z0, int((x1 - x0) / 1.7)
    for k in (0.42, 0.74):
        slab(b, x0, x1, y - 0.75, y - 0.05, z0 + h * k - 0.14, z0 + h * k, (0.42, 0.24, 0.11))
        for i in range(n):
            if (i * 5 + int(k * 10)) % 7 != 3:
                b.box((x0 + 0.9 + 1.7 * i, y - 0.42, z0 + h * k), (1.05, 0.5, (0.75, 1.0, 0.6)[(i + int(k * 10)) % 3]), goods[(i * 2 + int(k * 10)) % len(goods)], rough=0.4, shade=1.2)


# ---- row 0: small things
def roadster(b):
    P.auto(b, (0, 0, 0), 0.32, RED, "open", 1, 1.02)


def beach_buggy(b):
    """An open car with fat wheels and boards on its frame"""
    f = B.Here(b, (0, 0, 0), math.pi - 0.45)
    g = lambda u, v, z: tuple(f(u, v, z))
    Q = np.array([(-4.2, -1.5), (1.5, -1.8), (4.4, -1.0), (4.8, 0), (4.4, 1.0), (1.5, 1.8), (-4.2, 1.5)])
    P.prism(b, g, Q * 0.94, 1.0, 2.6, YELLOW, to=Q, rough=0.25, coat=0.9)
    b.quad([g(-2.6, -1.2, 2.65), g(1.4, -1.3, 2.65), g(1.4, 1.3, 2.65), g(-2.6, 1.2, 2.65)], (0.05, 0.04, 0.04))
    for u in (-3.0, 3.0):
        for v in (-1, 1):
            P.wheel(b, g, u, v * 2.7, 1.25 if u < 0 else 1.1, 1.25 if u < 0 else 1.1, 1.3)
    for v in (-1.3, 1.3):
        for a, e in (((1.6, v, 2.6), (0.8, v, 5.4)), ((0.8, v, 5.4), (-2.8, v, 5.4)), ((-2.8, v, 5.4), (-3.4, v, 2.5))):
            b.bar(g(*a), g(*e), 0.18, WHITE, 5)
        b.ball(g(4.6, v * 0.6, 2.5), 0.42, (1.5, 1.3, 0.8), 6, pattern=255)
    for u in (0.8, -2.8):
        b.bar(g(u, -1.3, 5.4), g(u, 1.3, 5.4), 0.18, WHITE, 5)
    for v, c in ((-0.65, CORAL), (0.65, TEAL)):
        q = np.array([(-4.6, v - 0.35), (2.4, v - 0.5), (3.8, v), (2.4, v + 0.5), (-4.6, v + 0.35)])
        P.prism(b, g, q, 5.6, 5.85, c, rough=0.2, coat=0.9)
    P.figure(b, *g(-1.0, 0.6, 0)[:2], 1.7, math.pi - 0.45, "sit", WHITE, 4.6, fine=1)


def pelican(b):
    """A big sea bird on a post with a rope"""
    for x in (-3.4, 3.4):
        b.lathe((x, 0, 0), [(1.0, 0), (0.9, 3.6), (1.15, 3.8), (1.15, 4.3), (0, 4.6)], (0.36, 0.25, 0.15), 10, pattern=3)
        b.lathe((x, 0, 2.9), [(1.0, 0), (1.12, 0.2), (1.0, 0.4)], WHITE, 10)
    leash(b, (-2.5, 0, 3.0), (2.5, 0, 3.0), 1.4, 0.24, (0.62, 0.50, 0.32), 8)
    x = 3.4
    B.egg(b, (x, 0, 6.3), np.array((0, 1.05, 0)), np.array((0.25, 0, 1.0)), np.array((-1.7, 0, -0.35)), (0.50, 0.42, 0.33), 9, 10, shade=1.0)
    for v in (-0.9, 0.9):
        B.egg(b, (x + 0.35, v, 6.5), np.array((0, 0.25, 0)), np.array((0, 0, 0.7)), np.array((1.6, 0, 0.1)), (0.30, 0.25, 0.21), 7, 6, shade=1.0)
    b.bar((x - 1.2, 0, 6.6), (x - 1.7, 0, 8.2), 0.34, WHITE, 7, shade=1.0)
    b.ball((x - 1.8, 0, 8.3), 0.52, (0.86, 0.78, 0.55), 8, shade=1.0)
    b.add([(x - 2.1, 0.26, 8.4), (x - 2.1, -0.26, 8.4), (x - 4.6, 0, 7.4), (x - 2.3, 0, 7.4)], np.array([(0, 1, 0.4), (0, -1, 0.4), (-1, 0, 0.5), (0, -1, -0.4)]), [(0, 1, 2), (0, 2, 3), (1, 3, 2)], ORANGE)
    for v in (-0.4, 0.4):
        b.bar((x, v, 4.5), (x, v, 5.6), 0.13, ORANGE, 4)


def cool_box(b):
    f = C.frame(-0.5, 0, DOWN + 0.25)
    P.prism(b, f, P.outline(-3.2, 3.2, -1.9, 1.9, (0.6,) * 4, 2), 0, 3.4, TEAL, lid=(0.55, 0.70, 0.74), rough=0.35)
    P.rim(b, f, P.outline(-3.2, 3.2, -1.9, 1.9, (0.6,) * 4, 2), 3.0, 0.7, 0.25, WHITE, rough=0.35)
    P.slab(b, f, -1.3, 1.3, -2.1, -1.9, 1.0, 2.2, WHITE)
    P.slab(b, f, -3.25, 3.25, -1.96, -1.9, 0.5, 0.8, GOLD)
    for e in (-1, 1):
        P.slab(b, f, *sorted((e * 3.2, e * 3.6)), -0.9, 0.9, 2.0, 2.4, WHITE)
    P.prism(b, C.frame(-0.5, 1.6, DOWN + 0.25), P.outline(-3.3, 3.3, 0.6, 1.2, (0,) * 4), 3.0, 7.0, WHITE, rough=0.35)
    for i in range(6):
        x, y = -2.3 + 0.95 * i, 0.7 * math.sin(i * 2.4)
        c = (CORAL, GOLD, (0.10, 0.34, 0.10), WHITE, ORANGE, AQUA)[i]
        b.lathe(f(x, y, 2.6), [(0.42, 0), (0.42, 1.7), (0.17, 2.3), (0.17, 3.0), (0, 3.0)], c, 7, rough=0.1, coat=0.8)
    for i in range(9):
        b.box(f(-2.7 + 0.65 * i, -1.0 + 1.9 * ((i * 3) % 4) / 4, 3.25), (0.65, 0.65, 0.5), (0.72, 0.84, 0.86), i * 1.3, rough=0.08, coat=1.0)
    b.lathe((4.6, -1.0, 0), [(0.55, 0), (0.75, 2.2), (0.75, 2.25), (0, 2.1)], ORANGE, 10, rough=0.3)
    b.bar((4.6, -1.0, 1.6), (5.3, -1.3, 3.7), 0.09, WHITE, 5)


def day_at_sea(b):
    """A rolled towel, a big ball, a hat, a pair of slippers"""
    B.ball(b, (-3.0, 0.6, 2.4), 2.4, (CORAL, WHITE, TEAL, WHITE, GOLD, WHITE))
    b.lathe((2.6, 0.8, 0), [(2.7, 0.15), (2.7, 0.35), (1.35, 0.55), (1.25, 1.5), (0.7, 1.9), (0, 1.95)], (0.70, 0.54, 0.28), 16, pattern=33, id=1)
    b.lathe((2.6, 0.8, 0.55), [(1.42, 0), (1.36, 0.5)], CORAL, 16)
    for x, y, a in ((1.0, -2.6, 0.3), (2.5, -2.4, 0.05)):
        f = B.Here(b, (x, y, 0), a + math.pi / 2)
        g = lambda u, v, z, f=f: tuple(f(u, v, z))
        P.prism(b, g, np.array([(-1.2, -0.45), (0.9, -0.55), (1.3, 0), (0.9, 0.55), (-1.2, 0.45)]), 0, 0.32, TEAL)
        b.bar(g(0.7, 0, 0.35), g(-0.1, -0.5, 0.6), 0.10, WHITE, 4)
        b.bar(g(0.7, 0, 0.35), g(-0.1, 0.5, 0.6), 0.10, WHITE, 4)
    b.bar((-2.6, -2.9, 0.62), (0.2, -3.3, 0.62), 0.62, AQUA, 10)
    for q in (0.2, 0.5, 0.8):
        b.bar((-2.6 + 2.8 * q - 0.2, -2.9 - 0.4 * q, 0.62), (-2.6 + 2.8 * q + 0.2, -2.96 - 0.4 * q, 0.62), 0.66, WHITE, 10)


def wading_birds(b):
    """Two long-legged birds of tin, as people put them on a lawn, in a tuft of grass"""
    b.lathe((0, 0, 0), [(4.2, 0), (3.9, 0.45), (0, 0.6)], (0.16, 0.28, 0.06), 14, squash=0.7, pattern=21)
    for x, y, e, h, c in ((-1.8, 0.4, 1, 1.0, CORAL), (1.9, -0.4, -1, 0.78, (0.86, 0.42, 0.28))):
        f = lambda u, v, z: (x + e * u * h, y + v * h, 0.4 + z * h)
        for v in (-0.35, 0.35):
            b.bar(f(0.2, v, 0), f(0, v, 3.6), 0.10, (0.32, 0.26, 0.22), 4)
        B.egg(b, f(0, 0, 4.5), np.array((0, 0.8 * h, 0)), np.array((0, 0, 0.95 * h)), np.array((1.75 * h * e, 0, -0.25 * h)), c, 9, 10, shade=1.0, rough=0.4)
        b.add([f(-1.4, 0.3, 4.8), f(-1.4, -0.3, 4.8), f(-2.6, 0, 4.0)], np.tile((0, -0.4, 1.0), (3, 1)), [(0, 1, 2)], np.array(c) * 0.8)
        n = [f(1.4 + 0.75 * math.sin(t * 3.4) * (1 - 0.2 * t), 0, 4.5 + 3.3 * t) for t in np.linspace(0, 1, 8)]
        for q, w in zip(n, n[1:]):
            b.bar(q, w, 0.27 * h, c, 6, shade=1.0)
        b.ball(n[-1], 0.46 * h, c, 7, shade=1.0)
        b.bar(n[-1], np.array(n[-1]) + (e * 0.75 * h, 0, -0.25 * h), 0.18 * h, WHITE, 5)
        b.bar(np.array(n[-1]) + (e * 0.75 * h, 0, -0.25 * h), np.array(n[-1]) + (e * 0.95 * h, 0, -0.75 * h), 0.15 * h, DARK, 5)
    B.tuft(b, (0.2, 1.4, 0.3), b.rng, 3.2, 12)
    B.tuft(b, (-3.0, -0.8, 0.3), b.rng, 2.2, 8)


def radio(b):
    """Somebody sits on a bench and listens; the old portable radio stands beside him"""
    P.bench(b, 0, 0, DOWN, AQUA)
    P.figure(b, -1.9, -0.3, 0.9, DOWN, "sit", GOLD, 5, NAVY, fine=1)
    s, f0 = 0.44, C.frame(2.0, -0.1, DOWN)
    f = lambda u, d, z: f0(u * s, d * s, 2.0 + (z - 2.2) * s)
    P.prism(b, f, P.outline(-4.3, 4.3, -0.9, 0.9, (0.4,) * 4, 2), 2.2, 6.4, (0.55, 0.56, 0.55), rough=0.3, coat=0.5)
    n = np.array(f(0, -1, 0)) - np.array(f(0, 0, 0))
    for e in (-1, 1):
        for r_, c, o in ((1.45, DARK, 0.92), (1.1, (0.18, 0.18, 0.19), 0.98), (0.45, STEEL, 1.04)):
            disc(b, np.array(f(e * 2.6, -o - (1.5 - r_) * 0.1, 4.0)), n, r_ * s, c, 14)
    P.slab(b, f, -0.95, 0.95, -1.0, -0.9, 2.7, 4.3, TEAL)
    P.slab(b, f, -3.9, 3.9, -1.0, -0.9, 5.6, 6.0, CORAL)
    for i in range(4):
        b.cylinder(f(-0.9 + 0.6 * i, 0, 6.4), 0.1, 0.12, (GOLD, WHITE)[i % 2], 6)
    for a, e in (((-3.8, 0, 6.3), (-3.8, 0, 7.7)), ((-3.8, 0, 7.7), (3.8, 0, 7.7)), ((3.8, 0, 7.7), (3.8, 0, 6.3))):
        b.bar(f(*a), f(*e), 0.12, DARK, 5)
    b.bar(f(3.2, 0.5, 6.4), f(5.0, 0.5, 10.0), 0.05, STEEL, 4)


def skateboards(b):
    """Somebody rolls by, a second board leans on a small post"""
    def board(f, c):
        q = np.array([(-2.2, -0.62), (2.2, -0.62), (2.9, -0.3), (2.9, 0.3), (2.2, 0.62), (-2.2, 0.62), (-2.9, 0.3), (-2.9, -0.3)])
        P.prism(b, f, q, 0.62, 0.80, c, lid=(0.10, 0.10, 0.11))
        for u in (-1.7, 1.7):
            for v in (-0.5, 0.5):
                b.bar(f(u, v - 0.16, 0.32), f(u, v + 0.16, 0.32), 0.32, GOLD, 8)
                for w in (-0.17, 0.17):
                    disc(b, np.array(f(u, v + w, 0.32)), np.array(f(0, w, 0)) - np.array(f(0, 0, 0)), 0.32, GOLD, 8)
    h = B.Here(b, (-1.0, -0.8, 0), 0.25)
    board(lambda u, v, z: tuple(h(u, v, z)), CORAL)
    P.figure(b, -1.0, -0.8, 0.8, 0.25, "skate", TEAL, 5.6, CREAM, fine=1)
    b.lathe((4.0, 1.6, 0), [(0.8, 0), (0.7, 3.8), (0.95, 4.0), (0.6, 4.8), (0, 5.0)], WHITE, 10)
    b.lathe((4.0, 1.6, 3.0), [(0.76, 0), (0.76, 0.5)], CORAL, 10)
    c, s = math.cos(1.25), math.sin(1.25)
    board(lambda u, v, z: (3.0 + u * c * 0.32 - z * s + 0.6, 1.0 + v - 0.7, 3.0 + u * s + z * c * 0.3), AQUA)


def agave(b):
    """A pot with a big spiky plant"""
    b.lathe((0, 0, 0), [(2.0, 0), (2.9, 3.2), (3.2, 3.2), (3.2, 3.9), (2.7, 3.9), (2.6, 3.4), (0, 3.4)], WHITE, 14, rough=0.6)
    for i in range(7):                                                 # a zigzag around it
        a, e = i * math.tau / 7, (i + 0.5) * math.tau / 7
        for q, w, z0, z1 in ((a, e, 1.2, 2.3), (e, a + math.tau / 7, 2.3, 1.2)):
            r0, r1 = 2.05 + 0.29 * z0, 2.05 + 0.29 * z1
            b.bar((r0 * math.cos(q), r0 * math.sin(q), z0), (r1 * math.cos(w), r1 * math.sin(w), z1), 0.16, TEAL, 4)
    for i in range(17):
        a, up = i * 2.4, 0.25 + 1.1 * i / 17
        d, n = np.array((math.cos(a) * math.cos(up), math.sin(a) * math.cos(up), math.sin(up))), np.array((-math.sin(a), math.cos(a), 0))
        p, long = np.array((0, 0, 3.6)), 4.6 + 0.6 * math.sin(i * 5)
        m, t = p + d * long * 0.45 + n * 0.62, p + d * long * 0.45 - n * 0.62
        N = np.cross(d, n) * (1 if np.cross(d, n)[2] > 0 else -1)
        b.add([p + n * 0.3, m, p + d * long - (0, 0, 0.5), t, p - n * 0.3, p + d * long * 0.45 - N * 0.3], [N + n * 0.4, N + n * 0.6, N, N - n * 0.6, N - n * 0.4, N], [(0, 1, 5), (1, 2, 5), (2, 3, 5), (3, 4, 5), (4, 0, 5)], [(0.12, 0.26, 0.12), (0.26, 0.44, 0.22), (0.55, 0.50, 0.20), (0.26, 0.44, 0.22), (0.12, 0.26, 0.12), (0.10, 0.25, 0.13)], rough=0.6)


def life_ring(b):
    """The post with the ring that is thrown to swimmers"""
    slab(b, -0.5, 0.5, -0.4, 0.4, 0, 8.6, WHITE)
    slab(b, -2.6, 2.6, -0.55, -0.35, 2.4, 7.8, TEAL)
    slab(b, -2.9, 2.9, -0.8, 0.5, 7.8, 8.3, WHITE)
    a = np.linspace(0, math.tau, 17)
    for i in range(16):
        f = lambda t: (1.65 * math.cos(t), -1.0, 5.1 + 1.65 * math.sin(t))
        b.bar(f(a[i]), f(a[i + 1]), 0.55, CORAL if i // 2 % 2 else WHITE, 8, rough=0.4)
    leash(b, (1.6, -0.9, 3.4), (3.6, -0.6, 0.2), 0.5, 0.13, (0.75, 0.60, 0.35))
    for i in range(3):
        b.lathe((3.7, -0.4, 0.15 + 0.28 * i), [(1.0, -0.14), (1.18, 0), (1.0, 0.14)], (0.75, 0.60, 0.35), 12)
    for x, y, s in ((-2.6, 0.6, 1.4), (-1.4, 1.2, 1.0)):
        b.ball((x, y, s * 0.3), s, (0.42, 0.36, 0.28), 8, bumps=0.2, squash=0.7)


def dog_and_hydrant(b):
    b.lathe((-2.2, 0, 0), [(1.5, 0), (1.5, 0.5), (1.0, 0.6), (1.0, 3.6), (1.35, 3.7), (1.35, 4.1), (1.0, 4.9), (0.4, 5.3), (0.4, 5.8), (0, 5.8)], YELLOW, 14, rough=0.35, coat=0.5)
    for a in (0, math.pi, -math.pi / 2):
        d = np.array((math.cos(a), math.sin(a), 0))
        b.bar(np.array((-2.2, 0, 2.8)) + d * 0.8, np.array((-2.2, 0, 2.8)) + d * 1.6, 0.52, TEAL, 8)
        disc(b, np.array((-2.2, 0, 2.8)) + d * 1.6, d, 0.52, TEAL, 8)
    c = (0.62, 0.40, 0.20)                                             # the dog looks up
    f = B.Here(b, (2.0, -0.2, 0), math.pi + 0.5)
    g = lambda u, v, z: tuple(f(u, v, z))
    B.egg(b, g(0, 0, 2.2), (f(0, 0.85, 0) - f.p), np.array((0, 0, 0.9)), (f(1.9, 0, 0.1) - f.p), c, 9, 9)
    for u in (-1.1, 1.1):
        for v in (-0.45, 0.45):
            b.bar(g(u, v, 1.9), g(u + 0.1, v, 0), 0.27, c, 5)
    b.bar(g(1.4, 0, 2.6), g(2.1, 0, 3.7), 0.50, c, 6)
    b.ball(g(2.2, 0, 3.9), 0.75, c, 8)
    b.bar(g(2.4, 0, 3.8), g(3.2, 0, 3.6), 0.36, WHITE, 6)
    b.ball(g(3.25, 0, 3.75), 0.18, DARK, 5)
    for v in (-0.6, 0.6):
        B.egg(b, g(2.0, v, 3.9), (f(0.3, 0, 0) - f.p), (f(0, 0.12, 0) - f.p), np.array((0, 0, 0.7)), np.array(c) * 0.55, 6, 5)
    b.bar(g(-1.7, 0, 2.6), g(-2.7, 0, 3.8), 0.17, c, 5)
    b.lathe(g(1.65, 0, 2.9), [(0.58, 0), (0.60, 0.3)], RED, 8)


def coconut(b):
    """Two big coconuts with straws and a paper shade on a round board"""
    b.lathe((0, 0, 0), [(4.0, 0), (4.0, 0.5), (0, 0.52)], (0.52, 0.32, 0.16), 18, pattern=3)
    for x, y, s in ((-1.4, 0.2, 1.9), (2.0, -0.6, 1.45)):
        b.lathe((x, y, 0.5), [(s * 0.55, 0), (s * 0.86, s * 0.30), (s, s * 0.75), (s, s * 1.1), (s * 0.92, s * 1.45), (s * 0.80, s * 1.50), (s * 0.70, s * 1.42), (0, s * 1.35)], (0.12, 0.30, 0.06) if x < 0 else (0.36, 0.22, 0.11), 14, pattern=3)
        b.lathe((x, y, 0.5 + s * 1.38), [(s * 0.70, 0), (0, 0.03)], (0.78, 0.74, 0.62), 12)
    b.bar((-1.6, 0.2, 2.6), (-0.4, -0.3, 6.0), 0.13, CORAL, 6)
    b.bar((-0.4, -0.3, 6.0), (0.6, -0.6, 6.2), 0.13, CORAL, 6)
    P.shade(b, (-2.4, 0.4, 2.8), 3.8, 1.7, GOLD, CORAL, 8, 0.15, 2.8)
    b.bar((2.1, -0.6, 2.0), (2.8, -1.0, 4.6), 0.11, WHITE, 6)
    for i in range(3):
        P.flowers(b, (-0.2 + 1.2 * i, -2.3 + 0.5 * i, 0.5), 0.45, (0.82, 0.30, 0.20), 3)


def gull_and_chips(b):
    """A gull has found a lost paper cone"""
    B.gull(b, (-1.4, 0, 0), 0.3, 1.1)
    f = B.Here(b, (3.0, -0.6, 0.8), 0.5)
    for i in range(8):
        a, e = i * math.tau / 8, (i + 1) * math.tau / 8
        q = [(-2.2, 0, -0.5), (0.8, 1.25 * math.cos(a), 0.2 + 1.0 * math.sin(a)), (0.8, 1.25 * math.cos(e), 0.2 + 1.0 * math.sin(e))]
        b.add([f(*w) for w in q], np.tile(f(0, math.cos(a + 0.4), math.sin(a + 0.4)) - f.p, (3, 1)), [(0, 1, 2)], CORAL if i % 2 else WHITE)
    for i in range(9):
        a = i * 2.4
        q = f(0.3, 0.7 * math.cos(a), 0.2 + 0.6 * math.sin(a))
        b.bar(q, f(1.9 + 0.3 * math.sin(i * 3), 1.0 * math.cos(a), 0.25 + 0.75 * math.sin(a)), 0.17, (0.82, 0.55, 0.14), 4)
    for i in range(6):
        x, y = 0.6 + 0.5 * i, -2.2 + 0.7 * math.sin(i * 2)
        b.bar((x, y, 0.17), (x + 1.1 * math.cos(i), y + 1.1 * math.sin(i), 0.17), 0.17, (0.82, 0.55, 0.14), 4)


def meters(b):
    """Two parking meters like flowers, a bush at their foot"""
    for x, c in ((-1.6, TEAL), (1.6, CORAL)):
        b.lathe((x, 0, 0), [(0.7, 0), (0.3, 0.5), (0.26, 5.4)], STEEL, 8, metal=1.0, rough=0.3)
        P.prism(b, C.frame(x, 0, DOWN), P.outline(-0.85, 0.85, -0.6, 0.6, (0.25,) * 4, 2), 5.4, 7.3, c, rough=0.3, coat=0.7)
        b.ball((x, 0, 7.3), 0.85, c, 10, rough=0.3, coat=0.7)
        disc(b, np.array((x, -0.90, 7.2)), (0, -1, 0), 0.55, WHITE, 12)
        slab(b, x - 0.08, x + 0.08, -0.98, -0.92, 7.2, 7.6, DARK)
    P.prism(b, at, P.outline(-3.6, 3.6, -0.9, 1.4, (1.1,) * 4, 3), 0, 0.9, CREAM, lid=(0.10, 0.07, 0.04))
    for i in range(5):
        if i % 2:
            P.flowers(b, (-2.9 + 1.45 * i, 0.4, 0.9), 0.55, (0.80, 0.14, 0.07), 5)
        else:
            P.bush(b, (-2.9 + 1.45 * i, 0.5, 1.1), 0.75)


def castle(b):
    """A little castle of sand with bucket and spade"""
    wet = np.array(SAND) * 0.85
    b.lathe((0, 0, 0), [(5.2, 0), (4.6, 0.5), (0, 0.8)], SAND, 18, squash=0.8, pattern=33, id=0)
    for x, y, r, h in ((-2.2, 0.6, 0.9, 3.0), (1.2, 0.9, 1.0, 3.7), (-0.6, -1.4, 0.8, 2.3), (-0.5, 0.8, 1.2, 4.6)):
        b.lathe((x, y, 0.4), [(r * 1.1, 0), (r * 0.9, h), (r * 1.15, h + 0.15), (r * 1.15, h + 0.6), (0, h + 0.55)], wet, 10, pattern=33, id=0)
        for i in range(5):
            a = i * math.tau / 5
            b.box((x + r * math.cos(a) * 0.9, y + r * math.sin(a) * 0.9, h + 0.95), (0.42, 0.42, 0.5), wet, a)
    b.bar((-0.5, 0.8, 5.2), (-0.5, 0.8, 7.9), 0.09, WOOD, 4)
    b.add([(-0.5, 0.8, 7.8), (-0.5, 0.8, 6.6), (1.2, 0.6, 7.2)], np.tile((0, -1, 0.3), (3, 1)), [(0, 1, 2)], RED)
    slab(b, -2.0, 1.0, -0.6, 0.2, 0.4, 2.0, wet, pattern=33, id=0)
    b.lathe((3.6, -0.6, 0.3), [(0.85, 0), (1.2, 2.1), (1.3, 2.1), (1.3, 2.35), (1.0, 2.3), (0, 1.9)], TEAL, 12, rough=0.3, coat=0.5)
    b.bar((2.0, -2.6, 0.5), (4.4, -2.9, 1.0), 0.17, CORAL, 5)
    b.box((1.4, -2.55, 0.2), (1.3, 0.9, 0.2), CORAL, -0.1)


ROW0 = [("open car", roadster), ("bird on a post", pelican), ("cool box", cool_box), ("ball, hat, slippers", day_at_sea), ("tin birds", wading_birds), ("radio", radio), ("skater", skateboards), ("spiky plant", agave), ("buggy", beach_buggy),
        ("life ring", life_ring), ("dog and hydrant", dog_and_hydrant), ("coconuts", coconut), ("gull and chips", gull_and_chips), ("parking meters", meters), ("sand castle", castle)]


# ---- row 1: stands, cars, small gardens
def food_van(b):
    """A round old van that sells ice, with an awning, a big cone on its roof and guests"""
    pad(b, 38, 24, 0.35, TILE, r=5)
    Q = P.outline(-12, 10, -1, 9, (3, 3, 3, 3), 4)
    P.prism(b, at, Q, 1.6, 6.2, MINT, rough=0.3, coat=0.8)
    P.prism(b, at, Q, 6.2, 13.2, CREAM, rough=0.3, coat=0.8)
    P.prism(b, at, P.grown(Q, -1.2), 13.2, 14.4, WHITE, rough=0.3)
    P.rim(b, at, Q, 6.0, 0.6, 0.2, WHITE, under=False)
    slab(b, 9.5, 14, 0, 8, 1.6, 7, MINT, rough=0.3, coat=0.8)
    slab(b, 10, 11.4, 0.6, 7.4, 7, 11.6, (0.03, 0.06, 0.07), rough=0.05, coat=1.0)
    for x in (-8, 9.5):
        for y in (-0.9, 9.0):
            P.wheel(b, at, x, y, 1.9, 1.9, 1.0)
    shop_inside(b, -9, 3, -1.3, 7, 12, (CORAL, WHITE, TEAL, GOLD, MINT))
    slab(b, -9.6, 3.6, -4.2, -0.9, 6.4, 7.0, WHITE)
    for i in range(5):                                                 # what it sells
        b.lathe((-7.6 + 2.2 * i, -3.5, 7.0), [(0.35, 0), (0.62, 1.1), (0, 1.1)], (0.75, 0.50, 0.22), 7)
        b.ball((-7.6 + 2.2 * i, -3.5, 8.4), 0.66, (CORAL, MINT, WHITE, GOLD, (0.35, 0.18, 0.09))[i], 7)
    seller(b, -4.3, -2.5, 7.0, TEAL, P.BROWN[0])
    n = 8
    C.paint(b, [(-10, -6, 11.0), (4, -6, 11.0), (4, -1, 13.0), (-10, -1, 13.0)], CORAL, (0, n), (0, 1), id=6, shade=1.0)
    C.paint(b, [(-10, -6, 9.9), (4, -6, 9.9), (4, -6, 11.0), (-10, -6, 11.0)], CORAL, (0, n), (0, 1), id=6, shade=1.0)
    b.lathe((-6, 4, 14.4), [(0.4, 0), (2.3, 4.4), (2.5, 4.6)], (0.78, 0.50, 0.20), 10, pattern=3)
    for z, r, c in ((19.4, 2.5, WHITE), (21.4, 1.8, CORAL)):
        b.ball((-6, 4, z), r, c, 10, bumps=0.08, shade=1.0)
    P.figure(b, -6, -7.6, 0.4, math.pi / 2, "stand", TEAL, fine=1)
    P.figure(b, -1.6, -8.4, 0.4, math.pi / 2 + 0.4, "stand", GOLD, h=3.8, fine=1)
    P.table(b, 12, -6, 0.4, CORAL, WHITE, True, 11, 5.4)


def orange_bar(b):
    """A juice bar that is itself a big orange"""
    pad(b, 30, 25, 0.35, (0.50, 0.62, 0.60), r=9)
    b.lathe((0, 3, 0), [(7.2, 0.3), (7.2, 5.4), (8.4, 5.4), (8.4, 6.2), (0, 6.3)], WHITE, 18)
    for i in range(9):
        a = i * math.tau / 9 + 0.2
        b.bar((7.35 * math.cos(a), 3 + 7.35 * math.sin(a), 0.5), (7.35 * math.cos(a), 3 + 7.35 * math.sin(a), 5.2), 0.45, TEAL, 5)
    for i in range(6):
        a = i * math.tau / 6 + 0.52
        b.bar((6.6 * math.cos(a), 3 + 6.6 * math.sin(a), 6.2), (6.6 * math.cos(a), 3 + 6.6 * math.sin(a), 11.6), 0.35, WHITE, 5)
    t = np.linspace(0, math.pi / 2, 7)
    b.lathe((0, 3, 11.4), [(9.6 * math.cos(q), 9.0 * math.sin(q)) for q in t], ORANGE, 20, rough=0.45, coat=0.3)
    b.lathe((0, 3, 10.7), [(9.6, 0.7), (9.9, 0.2), (0, 0)], (0.90, 0.62, 0.20), 20)
    for i in range(5):
        a = i * math.tau / 5
        q = [(0, 3, 20.3), (3.4 * math.cos(a - 0.35), 3 + 3.4 * math.sin(a - 0.35), 20.6), (5.6 * math.cos(a), 3 + 5.6 * math.sin(a), 19.4), (3.4 * math.cos(a + 0.35), 3 + 3.4 * math.sin(a + 0.35), 20.6)]
        b.quad(q, (0.12, 0.30, 0.05), shade=1.0)
    b.bar((0, 3, 20), (0.6, 3, 23), 0.45, (0.12, 0.26, 0.05), 6)
    P.figure(b, 0, 2.4, 2.2, DOWN, "stand", CORAL, 5.6, fine=1)
    for i, x in enumerate((-8.5, -4.2, 4.2, 8.5)):
        y = 3 - math.sqrt(max(11.0 ** 2 - x * x, 0))
        b.cylinder((x, y, 0.3), 0.25, 2.7, STEEL, 5)
        b.cylinder((x, y, 3.0), 1.1, 0.5, CORAL, 10)
        if i in (0, 3):
            P.figure(b, x, y, 2.6, math.atan2(3 - y, -x), "sit", (TEAL, WHITE)[i // 3], 5, fine=1)
    for i in range(6):
        a = -math.pi / 2 + (i - 2.5) * 0.34
        b.ball((7.7 * math.cos(a), 3 + 7.7 * math.sin(a), 6.9), 0.72, (ORANGE, GOLD, (0.14, 0.34, 0.05))[i % 3], 7)


def guard(b):
    b.lathe((0, 0, 0), [(16.5, 0), (13, 0.6), (0, 1.0)], SAND, 22, squash=0.72, pattern=33, id=0)
    P.hut(b, 0, -1.6, DOWN, AQUA, CORAL, WHITE, 1, 0.66)
    B.tuft(b, (-12, 3, 0.4), b.rng, 5, 12)
    B.tuft(b, (12.5, 1, 0.4), b.rng, 4, 12)
    board(b, (10.5, -4.5, 0.4), DOWN, 11, GOLD, TEAL, 0.1)


def board_rack(b):
    """Boards to hire on a rack, a shower with somebody under it"""
    pad(b, 36, 18, 0.45, (0.46, 0.32, 0.19), None, wave=0.02)
    for x in (-16, 3):
        slab(b, x - 0.5, x + 0.5, 2, 3, 0.4, 12, WHITE)
    for z in (4, 9.5):
        slab(b, -16.5, 3.5, 1.6, 2.2, z, z + 0.7, TEAL)
    for i, (one, two, h) in enumerate(((CORAL, WHITE, 17), (WHITE, TEAL, 19), (GOLD, NAVY, 15.5), (AQUA, WHITE, 18), (ORANGE, CREAM, 16.5))):
        board(b, (-14 + 3.7 * i, 0.4, 0.4), DOWN, h, one, two, -0.07)
    slab(b, 9, 10, 2, 3, 0.4, 17, WHITE)
    b.bar((9.5, 2.5, 16.4), (9.5, -1.6, 16.8), 0.32, STEEL, 6)
    b.lathe((9.5, -1.8, 16.0), [(1.2, 0), (0.3, 0.8)], STEEL, 10)
    for i in range(7):
        a = i * 0.9
        b.bar((9.5 + 0.7 * math.cos(a), -1.8 + 0.7 * math.sin(a), 16), (9.5 + 1.5 * math.cos(a), -1.8 + 1.5 * math.sin(a), 6 + (i % 3)), 0.07, (0.75, 0.88, 0.90), 3, shade=1.0)
    b.lathe((9.5, -1.8, 0.4), [(3.2, 0), (3.2, 0.35), (0, 0.36)], (0.40, 0.55, 0.56), 16, rough=0.15, coat=0.8)
    P.figure(b, 9.5, -1.8, 0.7, DOWN, "stand", CORAL, 5.4, fine=1)
    P.figure(b, 15, -4, 0.4, math.pi - 0.3, "walk", TEAL, 5.4, fine=1)


def bus_stop(b):
    """A stop with a roof like a wing and round glass, people wait"""
    pad(b, 34, 16, 0.6, STONE, (0.70, 0.64, 0.54), 2.5)
    Q = P.outline(-13, 13, 1, 6, (0, 0, 4, 4), 4)
    for i in range(len(Q)):
        j = (i + 1) % len(Q)
        if Q[i][1] > 1.5 or Q[j][1] > 1.5:
            b.quad([at(*Q[i], 1.4), at(*Q[j], 1.4), at(*Q[j], 11), at(*Q[i], 11)], (0.24, 0.44, 0.47), rough=0.06, coat=1.0)
            b.bar(at(*Q[i], 0.6), at(*Q[i], 12), 0.26, WHITE, 4)
    R = P.outline(-15.5, 15.5, -4, 7.5, (5, 5, 5, 5), 5)
    P.prism(b, at, R, 12, 13.3, WHITE, rough=0.4)
    P.rim(b, at, R, 12.4, 0.5, 0.25, CORAL, under=False)
    b.quad([at(-15, -3.5, 11.98), at(-15, 7, 11.98), at(15, 7, 11.98), at(15, -3.5, 11.98)], CREAM, shade=0.7)
    P.prism(b, at, P.outline(-9, 9, -1, 5, (3,) * 4, 4), 13.3, 14.4, TEAL)
    P.fins(b, at, 0, 2, 14.4, 21, 3, 1.6, 2.4, WHITE, 0.7)
    slab(b, -8, 8, 2.6, 4.6, 2.2, 2.7, CORAL)
    for x in (-6, 6):
        slab(b, x - 0.3, x + 0.3, 3, 4.2, 0.6, 2.2, WHITE)
    P.figure(b, -4, 3.2, 1.7, DOWN, "sit", GOLD, 5, fine=1)
    P.figure(b, 3.4, 3.2, 1.7, DOWN, "sit", TEAL, 5, fine=1)
    P.figure(b, 10.6, -2.4, 0.6, math.pi, "stand", WHITE, 5.2, fine=1)
    b.bar((-14.5, -5.5, 0.6), (-14.5, -5.5, 13), 0.3, STEEL, 6)
    disc(b, np.array((-14.5, -5.9, 14.2)), (0, -1, 0), 2.1, TEAL, 16)
    disc(b, np.array((-14.5, -6.0, 14.2)), (0, -1, 0), 1.5, WHITE, 14)
    slab(b, -15.4, -13.6, -6.1, -6.05, 13.6, 14.8, TEAL)
    P.fan_palm(b, (14.6, 5.6, 0.5), 5, b.rng, 8)


def cafe(b):
    """Tables under shades, a hedge, a counter with a striped roof"""
    pad(b, 44, 25, 0.5, (0.62, 0.50, 0.38), r=4)
    for x0, x1 in ((-21, -6), (6, 21)):
        slab(b, x0, x1, -11.6, -9.6, 0.5, 2.4, WHITE)
        for x in np.arange(x0 + 1.4, x1 - 0.6, 3.6):
            (P.flowers if int(x) % 3 == 0 else P.bush)(b, (x, -10.6, 1.9), 1.6)
    for i, (x, y) in enumerate(((-15, -3.6), (-3, -2.2), (11, -4))):
        P.table(b, x, y, 0.5, (CORAL, TEAL, GOLD)[i], WHITE, True, 12, 6)
    slab(b, -11, 11, 7, 11.5, 0.5, 6, AQUA)
    slab(b, -11.8, 11.8, 6.2, 11.9, 6, 6.8, WHITE)
    for x in (-11, 11):
        b.bar((x, 6.6, 6.5), (x, 6.6, 15), 0.35, WHITE, 5)
        b.bar((x, 11.4, 6.5), (x, 11.4, 17), 0.35, WHITE, 5)
    C.paint(b, [(-12.4, 3.2, 14), (12.4, 3.2, 14), (12.4, 12, 17.4), (-12.4, 12, 17.4)], TEAL, (0, 9), (0, 1), id=6, shade=1.0)
    C.paint(b, [(-12.4, 3.2, 12.7), (12.4, 3.2, 12.7), (12.4, 3.2, 14), (-12.4, 3.2, 14)], TEAL, (0, 9), (0, 1), id=6, shade=1.0)
    slab(b, -11, 11, 11.5, 12, 6, 16.8, (0.40, 0.52, 0.50))
    for i in range(11):
        b.cylinder((-9.6 + 1.9 * i, 11.2, 9.2), 0.42, 1.8, (ORANGE, (0.10, 0.34, 0.10), CORAL, GOLD)[i % 4], 6, rough=0.15, coat=0.7)
    slab(b, -10.6, 10.6, 10.6, 11.5, 8.7, 9.2, WOOD)
    P.figure(b, 2, 9.6, 2.6, DOWN, "stand", WHITE, 5.4, fine=1)
    P.figure(b, -7, 1.6, 0.5, 0.5, "walk", WHITE, 5.2, DARK, fine=1)


def scooters(b):
    """Scooters to hire in a slanting row, a booth with a round roof"""
    pad(b, 42, 18, 0.35, (0.30, 0.31, 0.33), STONE, 3)
    for i, c in enumerate((CORAL, WHITE, TEAL, GOLD, AQUA)):
        P.scooter(b, -16.5 + 5.6 * i, -1.5, DOWN - 0.45, c, False, 1.12)
        slab(b, -19 + 5.6 * i, -18.7 + 5.6 * i, -6, 4, 0.38, 0.42, WHITE)
    Q = np.array([(15 + 4.4 * math.cos(a), 2 + 4.4 * math.sin(a)) for a in np.linspace(0, math.tau, 13)[:-1]])
    P.prism(b, at, Q, 0.4, 5.4, CORAL)
    P.prism(b, at, P.grown(Q, -0.4), 5.4, 11.5, (0.05, 0.12, 0.14), rough=0.06, coat=1.0)
    for q in Q[::2]:
        b.bar((*q, 5.4), (*q, 11.6), 0.3, WHITE, 5)
    b.lathe((15, 2, 11.4), [(6.2, 0), (6.4, 0.7), (4.6, 1.8), (0, 2.8)], WHITE, 18)
    b.bar((15, 2, 14), (15, 2, 18), 0.25, STEEL, 5)
    b.lathe((15, 2, 17), [(0.2, 0), (1.9, 1.7), (0.2, 3.4)], GOLD, 10, smooth=False)
    P.scooter(b, 4, -6.2, 0.1, YELLOW, True, 1.12)
    P.figure(b, 11.5, -5, 0.4, 2.4, "stand", TEAL, fine=1)


def boat_trailer(b):
    """A car with a speedboat behind it"""
    P.auto(b, (13, 0, 0), 0, WHITE, "suv", 1, 1.25)
    f = lambda u, v, z: (-8.0 + u, v, z)
    x = np.linspace(-1, 1, 11)
    half = 3.0 * np.where(x < 0, 1, np.maximum(1 - np.abs(x) ** 2.3, 0)) + 0.02
    top_ = 6.2 + 1.5 * np.clip(x, 0, 1) ** 1.5
    for e in (-1, 1):
        S = [[f(10 * x[i] * k, e * half[i] * w, z + (top_[i] - 6.2) * q + 1.4 * max(x[i], 0) ** 2 * (1 - q)) for i in range(11)] for k, w, z, q in ((0.92, 0.0, 2.6, 0), (0.95, 0.78, 3.8, 0.2), (0.98, 0.95, 4.9, 0.7), (1.0, 1.0, 6.2, 1))]
        B.sheet(b, S, np.array([[NAVY] * 11, [NAVY] * 11, [ORANGE] * 11, [ORANGE] * 11], float), away=f(0, 0, 5), sharp=True, rough=0.15, coat=0.9)
    for i in range(10):
        b.quad([f(10 * x[i], -half[i], top_[i]), f(10 * x[i + 1], -half[i + 1], top_[i + 1]), f(10 * x[i + 1], half[i + 1], top_[i + 1]), f(10 * x[i], half[i], top_[i])], WHITE if i > 5 else (0.62, 0.40, 0.22), rough=0.4, shade=1.0)
    b.quad([f(-10, 3, 6.2), f(-10, -3, 6.2), f(-9.2, -2.3, 3.6), f(-9.2, 2.3, 3.6)], NAVY, rough=0.2)
    b.quad([f(3.6, -2.2, 6.6), f(3.6, 2.2, 6.6), f(2.0, 1.8, 8.6), f(2.0, -1.8, 8.6)], (0.12, 0.24, 0.27), rough=0.05, coat=1.0)
    for u in (-1.5, -5.0):
        slab(b, -8 + u - 0.8, -8 + u + 0.8, -2.2, 2.2, 6.2, 7.3, CREAM)
        slab(b, -8 + u - 1.2, -8 + u - 0.8, -2.2, 2.2, 6.2, 8.6, CREAM)
    slab(b, -19.6, -17.8, -1, 1, 4.6, 8.4, (0.14, 0.15, 0.17), rough=0.3)
    for v in (-2.6, 2.6):
        b.bar((-15, v, 2.0), (0, v, 2.0), 0.3, STEEL, 5)
        b.bar((0, v, 2.0), (5.4, 0, 1.9), 0.3, STEEL, 5)
        b.bar((-14, v, 2), (-14, v * 0.9, 3.9), 0.25, STEEL, 4)
        b.bar((-4, v, 2), (-4, v * 0.9, 4.2), 0.25, STEEL, 4)
        P.wheel(b, at, -10.5, v * 1.4, 1.5, 1.5, 0.9)
    b.bar((-10.5, -3.4, 1.5), (-10.5, 3.4, 1.5), 0.25, STEEL, 5)
    b.bar((5.4, 0, 1.9), (6.4, 0, 1.9), 0.35, STEEL, 5)
    P.figure(b, -4, -6.0, 0, 2.7, "stand", CORAL, fine=1)


def palm_island(b):
    """Three palms in a round bed with a bench around it"""
    b.lathe((0, 0, 0), [(12.6, 0), (12.6, 0.35), (0, 0.4)], TILE, 24)
    b.lathe((0, 0, 0.3), [(7.6, 0), (7.6, 3.0), (6.8, 3.0), (6.6, 2.6), (0, 2.8)], WHITE, 22)
    b.lathe((0, 0, 0.3), [(9.8, 1.7), (9.8, 2.1), (7.6, 2.1)], CORAL, 22, smooth=False)
    for i in range(9):
        a = i * math.tau / 9
        b.bar((9.0 * math.cos(a), 9.0 * math.sin(a), 0.3), (9.0 * math.cos(a), 9.0 * math.sin(a), 2.1), 0.25, WHITE, 4)
    for x, y, h, a in ((-1.8, 0.8, 21, 2.4), (2.0, 1.4, 16, 0.4), (0.2, -1.8, 11.5, -1.6)):
        P.palm(b, (x, y, 2.6), h, b.rng, 0.34, 0.6, a, 0.08)
    for i in range(8):
        a = i * 0.785
        (P.flowers if i % 2 else P.fan_palm)(b, (4.6 * math.cos(a), 4.6 * math.sin(a), 2.8), *((1.3,) if i % 2 else (3.0, b.rng, 7)))
    P.figure(b, -2.6, -8.8, 1.2, DOWN, "sit", TEAL, 5, fine=1)
    P.figure(b, 4.2, -7.8, 1.2, DOWN + 0.4, "sit", CORAL, 5, fine=1)


def half_pipe(b):
    """A wave of wood to skate on"""
    t = np.linspace(0, 1, 9)
    z = 9.5 * t ** 2.4 + 0.3
    for e in (-1, 1):
        X = e * (4 + 11 * t)
        for i in range(8):
            q = [(X[i], -7, z[i]), (X[i + 1], -7, z[i + 1]), (X[i + 1], 8, z[i + 1]), (X[i], 8, z[i])]
            b.quad(q if e > 0 else q[::-1], (0.62, 0.44, 0.26), pattern=3, rough=0.4, shade=1.0)
            w = [(X[i], -7, 0), (X[i + 1], -7, 0), (X[i + 1], -7, z[i + 1]), (X[i], -7, z[i])]
            b.quad(w if e > 0 else w[::-1], TEAL if i % 2 else AQUA)
            w = [(X[i], 8, 0), (X[i + 1], 8, 0), (X[i + 1], 8, z[i + 1]), (X[i], 8, z[i])]
            b.quad(w if e < 0 else w[::-1], TEAL)
        slab(b, *sorted((e * 15, e * 20)), -7, 8, 9.2, 9.8, (0.62, 0.44, 0.26), pattern=3)
        slab(b, *sorted((e * 15, e * 15.4)), -7, 8, 0, 9.2, TEAL)
        b.bar((e * 15, -7, 9.8), (e * 15, 8, 9.8), 0.3, STEEL, 6, metal=1.0, rough=0.2)
        for y in (-6.6, 7.6):
            b.bar((e * 19.6, y, 0), (e * 19.6, y, 14.4), 0.35, WHITE, 5)
        for h in (12, 14.2):
            b.bar((e * 19.6, -6.6, h), (e * 19.6, 7.6, h), 0.22, WHITE, 4)
    slab(b, -4, 4, -7, 8, 0, 0.3, (0.62, 0.44, 0.26), pattern=3)
    P.figure(b, 17.5, -2, 9.8, math.pi, "stand", GOLD, fine=1)
    P.figure(b, 17.8, 3.4, 9.8, math.pi + 0.3, "stand", CORAL, fine=1)
    P.figure(b, -10.6, -1.6, 3.9, 0.3, "skate", CORAL, 5.2, NAVY, fine=1)
    slab(b, -12.8, -8.4, -2.2, -1.0, 3.35, 3.65, DARK)


def cruiser_stop(b):
    """A long old car with fins under a palm"""
    P.auto(b, (-2, -3, 0), math.pi + 0.06, AQUA, "cruiser", 1, 1.35, False)
    slab(b, -18, 18, 3.4, 10, 0, 0.8, STONE, pattern=3)
    P.palm(b, (9.5, 5.4, 0.8), 20, b.rng, 0.36, 0.7, 2.8, 0.14)
    P.palm(b, (-13.5, 5.6, 0.8), 15, b.rng, 0.38, 0.6, 0.6, 0.12)
    P.bed(b, at, P.outline(-17, -4, 5.4, 9.4, (1.8,) * 4, 3), 2.0, 9, CREAM)
    P.figure(b, 2.2, 5.0, 0.8, DOWN - 0.3, "stand", WHITE, fine=1)
    P.figure(b, 4.4, 5.4, 0.8, math.pi, "stand", CORAL, fine=1)
    for x in (0, 13):
        b.bar((x, 4.2, 0.8), (x, 4.2, 6), 0.24, STEEL, 5)
        b.ball((x, 4.2, 6.8), 0.95, TEAL, 8, squash=1.3)


def shell_fountain(b):
    """Water springs from a big shell"""
    b.lathe((0, 0, 0), [(12.4, 0), (12.4, 0.5), (11.2, 0.5), (11.0, 2.4), (11.6, 2.4), (11.6, 3.0), (10.2, 3.0), (10.0, 2.2)], WHITE, 26, rough=0.6)
    b.lathe((0, 0, 2.2), [(10.1, 0), (0, 0.05)], (0.05, 0.40, 0.44), 24, pattern=60, id=160, rough=0.1)
    b.lathe((0, 0.5, 2.2), [(2.4, 0), (1.3, 2.4), (1.2, 5)], CREAM, 12)
    g = np.linspace(0, math.pi, 12)
    for i in range(11):                                                # the shell stands upright behind the water
        q = [(0, 1.4, 6.8)] + [(7.2 * math.cos(a), 1.4 + 1.9 * math.sin(a), 7.2 + 8.6 * math.sin(a) ** 0.85) for a in (g[i], g[i + 1])]
        m = (np.array(q[1]) + q[2]) / 2 + (0, 0.7, 0.5)
        for a, e in ((q[1], m), (m, q[2])):
            b.add([q[0], a, e], np.tile((0.25 * (1 if e is m else -1), -1, 0.35), (3, 1)), [(0, 1, 2)], CORAL if i % 2 else (0.84, 0.52, 0.38), shade=1.0, rough=0.5)
    b.lathe((0, 0, 6.6), [(1.2, 0), (4.0, 0.8), (4.4, 1.6), (3.6, 1.6), (0, 1.2)], CREAM, 16)
    for i in range(9):
        a = math.pi + math.pi * (i + 0.5) / 9
        p = [np.array((4.0 * math.cos(a) * (1 + 1.1 * t), 4.0 * math.sin(a) * (1 + 1.1 * t), 8.0 + 3.0 * t - 8.6 * t * t)) for t in np.linspace(0, 1, 6)]
        for u, v in zip(p, p[1:]):
            b.bar(u, v, 0.24, (0.80, 0.90, 0.92), 4, rough=0.1, shade=1.0)
    for i in range(4):
        a = 0.785 + i * 1.571
        b.lathe((13.6 * math.cos(a), 11.4 * math.sin(a), 0), [(1.6, 0), (2.1, 2.2), (1.7, 2.2), (0, 2.1)], TEAL, 10)
        P.fan_palm(b, (13.6 * math.cos(a), 11.4 * math.sin(a), 2.2), 3.8, b.rng, 7)
    P.figure(b, -5.4, -12.2, 0, math.pi / 2 - 0.4, "stand", GOLD, 4.0, fine=1)


def fruit_cart(b):
    """A cart full of fruit with a big shade, a bicycle leans on it"""
    for i in range(4):
        x = -7.8 + 5.2 * i
        b.quad([(x - 2.4, -5.0, 4.4), (x + 2.4, -5.0, 4.4), (x + 2.4, 1.6, 6.8), (x - 2.4, 1.6, 6.8)], (0.30, 0.18, 0.08))
        for p_ in range(3):
            for q in range(4):
                b.ball((x - 1.5 + 1.5 * p_, -4.2 + 1.6 * q, 5.2 + 0.58 * q), 0.85, np.array((ORANGE, GOLD, (0.16, 0.38, 0.06), CORAL)[i]) * b.rng.uniform(0.85, 1.15), 5, rough=0.4)
    slab(b, -10.6, 10.6, -5.2, 2, 2.6, 4.3, MINT)
    for x in (-10.8, 10.8):
        disc(b, np.array((x, -1.6, 2.3)), (x, 0, 0), 2.3, DARK, 14)
        disc(b, np.array((x * 1.01, -1.6, 2.3)), (x, 0, 0), 1.8, CREAM, 14)
    for x in (-8, 8):
        b.bar((x, -4.6, 0), (x, -4.6, 2.7), 0.3, WOOD, 5)
    P.shade(b, (0, 1.0, 3), 16.5, 11.5, CORAL, WHITE, 12, 0.0)
    P.figure(b, 1.5, 4.6, 0, DOWN, "stand", WHITE, 5.8, fine=1)
    P.figure(b, -5.5, -8.2, 0, math.pi / 2, "stand", TEAL, 5.2, fine=1)
    for i, (x, y) in enumerate(((13.8, -2), (13.4, 2.2), (-13.6, 1))):
        b.lathe((x, y, 0), [(1.4, 0), (1.9, 2.6), (1.6, 2.6), (0, 2.0)], (0.50, 0.30, 0.14), 9, pattern=33, id=1)
        for k in range(5):
            b.ball((x + 0.9 * math.cos(k * 1.3), y + 0.9 * math.sin(k * 1.3), 2.7), 0.8, ((0.16, 0.36, 0.06), GOLD, CORAL)[i], 5)


def clock_column(b):
    """A clock of the thirties on a stepped foot, benches at both sides"""
    b.lathe((0, 0, 0), [(8.4, 0), (8.4, 0.8), (6.4, 0.8), (6.4, 1.6), (4.4, 1.6), (4.4, 2.6), (0, 2.6)], CREAM, 20, smooth=False)
    slab(b, -1.7, 1.7, -1.7, 1.7, 2.6, 16, CORAL)
    for i, x in enumerate((-1.1, 0, 1.1)):
        slab(b, x - 0.3, x + 0.3, -2.3, 2.3, 2.6, 14 + (1.5 if i == 1 else 0), WHITE)
        slab(b, -2.3, 2.3, x - 0.3, x + 0.3, 2.6, 14 + (1.5 if i == 1 else 0), WHITE)
    slab(b, -3.6, 3.6, -1.6, 1.6, 15.6, 22.4, TEAL)
    slab(b, -4.1, 4.1, -2.0, 2.0, 22.4, 23.3, WHITE)
    slab(b, -2.4, 2.4, -1.4, 1.4, 23.3, 23.9, CORAL)
    for turn, y in ((DOWN, -1.75), (-DOWN, 1.75)):
        disc(b, np.array((0, y, 19)), (0, y, 0), 3.0, GOLD, 20)
        C.picture(b, C.frame(0, y * 1.08, turn), -2.7, 2.7, 16.3, 21.7, 8, WHITE)
    for e in (-1, 1):
        P.bench(b, e * 12, 0, DOWN, TEAL)
        b.lathe((e * 17.6, 0.6, 0), [(1.3, 0), (1.8, 2.4), (0, 2.3)], WHITE, 9)
        P.fan_palm(b, (e * 17.6, 0.6, 2.2), 4.2, b.rng, 7)
    P.figure(b, -11, -0.4, 0.9, DOWN, "sit", GOLD, fine=1)
    P.figure(b, 5.4, -5.6, 0, 2.6, "walk", WHITE, fine=1)


def cabanas(b):
    """Two tents of striped cloth at the beach, long chairs before them"""
    b.lathe((0, 0, 0), [(21.5, 0), (18, 0.6), (0, 0.8)], SAND, 24, squash=0.56, pattern=33, id=0)
    for x, c in ((-9.5, TEAL), (8.5, CORAL)):
        for u in (-5.6, 5.6):
            for y in (-1, 7.6):
                b.bar((x + u, y, 0.4), (x + u, y, 11), 0.32, WHITE, 5)
        C.paint(b, [(x + 5.6, 7.6, 0.6), (x - 5.6, 7.6, 0.6), (x - 5.6, 7.6, 11), (x + 5.6, 7.6, 11)], c, (0, 6), (0, 1), id=6)
        for e in (-1, 1):
            C.paint(b, [(x + e * 5.6, 2.6, 0.6), (x + e * 5.6, 7.6, 0.6), (x + e * 5.6, 7.6, 11), (x + e * 5.6, 2.6, 11)], c, (0, 3), (0, 1), id=6)
        q = [(x - 6.2, -1.6, 11), (x + 6.2, -1.6, 11), (x + 6.2, 8.2, 11), (x - 6.2, 8.2, 11)]
        tip = (x, 3.3, 16.5)
        for i in range(4):
            T = np.array([q[i], q[(i + 1) % 4], tip])
            b.add(T, np.tile(np.cross(T[1] - T[0], T[2] - T[0]), (3, 1)), [(0, 1, 2)], WHITE if i % 2 else c, shade=1.0)
            a, e = np.array(q[i]), np.array(q[(i + 1) % 4])
            for k in range(5):
                u, v = a + (e - a) * k / 5, a + (e - a) * (k + 1) / 5
                b.add([u, v, (u + v) / 2 - (0, 0, 1.5)], np.tile((*((u + v) / 2 - (x, 3.3, 11))[:2], 0), (3, 1)), [(0, 1, 2)], c if k % 2 else WHITE, shade=1.0)
        b.ball((x, 3.3, 16.8), 0.6, GOLD, 6)
        P.lounger(b, x - 2.4, -1.4, DOWN + 0.1 + math.pi, c, 0.7, x < 0)
        P.lounger(b, x + 2.6, -1.8, DOWN - 0.1 + math.pi, WHITE, 0.7, False)
    b.cylinder((0, -3, 0.7), 1.2, 2.0, WHITE, 10)
    b.lathe((0, -3, 2.7), [(0.3, 0), (0.6, 1.3), (0, 1.2)], ORANGE, 8)
    P.figure(b, 16.4, -5, 0.5, 2.8, "walk", WHITE, fine=1)


def strong_beach(b):
    """Bars and weights where people show how strong they are"""
    pad(b, 38, 20, 0.4, (0.12, 0.26, 0.36), CREAM, 3)
    for x in (-15, -8, -1):
        b.bar((x, 4, 0.4), (x, 4, 14), 0.4, GOLD, 6)
    b.bar((-15, 4, 14), (-1, 4, 14), 0.32, STEEL, 6)
    P.figure(b, -11.4, 4, 7.4, DOWN, "stand", CORAL, 5.6, NAVY, fine=1)
    for q in (-0.55, 0.55):
        b.bar((-11.4 + q, 4, 11.6), (-11.4 + q, 4, 14), 0.17, P.BROWN[0], 4)
    slab(b, 5, 7.4, -1, 6, 2.2, 2.9, RED)
    for y in (0, 5):
        slab(b, 5.4, 7, y, y + 0.5, 0.4, 2.2, STEEL)
    P.figure(b, 6.2, 1.8, 3.0, math.pi / 2, "lie", WHITE, 5.4, fine=1)
    for e in (-1, 1):
        b.bar((6.2, 4.2, 2.9), (6.2 + e * 1.0, 4.2, 6.2), 0.18, P.BROWN[1], 4)
        for k, r_ in ((4.4, 1.6), (5.0, 1.25)):
            b.bar((6.2 + e * k, 4.2, 6.3), (6.2 + e * (k + 0.45), 4.2, 6.3), r_, DARK if r_ > 1.5 else CORAL, 12)
            disc(b, np.array((6.2 + e * (k + 0.46), 4.2, 6.3)), (e, 0, 0), r_, DARK if r_ > 1.5 else CORAL, 12)
    b.bar((0.8, 4.2, 6.3), (11.6, 4.2, 6.3), 0.17, STEEL, 5)
    P.figure(b, 14.4, -2.5, 0.4, 2.5, "stand", TEAL, 5.6, fine=1)
    P.figure(b, -4, -4.6, 0.4, 0.4, "run", GOLD, 5.4, fine=1)
    for i in range(5):
        b.bar((12 + 1.4 * i, 7, 1.0), (12 + 1.4 * i, 8.4, 1.0), 0.55, (NAVY, CORAL)[i % 2], 8)
    slab(b, 10.8, 18.6, 6.6, 8.8, 0.4, 0.7, WHITE)
    P.palm(b, (-14, 5, 0.4), 21, b.rng, 0.34, 0.6, 0.3, 0.1)


def playground(b):
    """A slide, a swing and a spring horse on soft ground"""
    pad(b, 42, 23, 0.4, (0.10, 0.36, 0.40), CREAM, 7, pattern=0, rough=0.8)
    for x in (-16, -8):
        for y in (0, 7):
            b.bar((x, y, 0.4), (x, y, 14), 0.5, CORAL, 6)
    slab(b, -16.4, -7.6, -0.4, 7.4, 8, 8.8, GOLD)
    q = [(-17.4, -1.4, 14), (-6.6, -1.4, 14), (-6.6, 8.4, 14), (-17.4, 8.4, 14)]
    for i in range(4):
        T = np.array([q[i], q[(i + 1) % 4], (-12, 3.5, 19.5)])
        b.add(T, np.tile(np.cross(T[1] - T[0], T[2] - T[0]), (3, 1)), [(0, 1, 2)], WHITE if i % 2 else TEAL, shade=1.0)
    u = np.linspace(0, 1, 8)
    X, Z = -7.8 + 14 * u, 0.9 + 7.8 * (0.5 + 0.5 * np.cos(math.pi * u))
    for i in range(7):
        b.quad([(X[i], 1.2, Z[i]), (X[i + 1], 1.2, Z[i + 1]), (X[i + 1], 5.6, Z[i + 1]), (X[i], 5.6, Z[i])], GOLD, rough=0.25, shade=1.0)
        for y in (1.2, 5.6):
            b.bar((X[i], y, Z[i] + 0.7), (X[i + 1], y, Z[i + 1] + 0.7), 0.45, ORANGE, 5)
    for i in range(5):
        b.bar((-15.6, -1 - 0.4 * (4 - i), 1 + 1.6 * i), (-9, -1 - 0.4 * (4 - i), 1 + 1.6 * i), 0.3, WHITE, 5)
    for x in (9, 19):
        for y in (-1, 7):
            b.bar((x, y, 0.4), (x, 3, 13.5), 0.4, TEAL, 6)
    b.bar((8.6, 3, 13.5), (19.4, 3, 13.5), 0.45, TEAL, 6)
    for x, e in ((11.6, -3.0), (16.4, 1.6)):
        for k in (-0.9, 0.9):
            b.bar((x + k, 3, 13.4), (x + k, 3 + e, 4.2), 0.1, STEEL, 3)
        slab(b, x - 1.3, x + 1.3, 2.3 + e, 3.7 + e, 3.8, 4.2, CORAL)
    P.figure(b, 11.6, 0.2, 3.1, DOWN, "sit", GOLD, 4, fine=1)
    P.figure(b, 4.4, 3.4, 0.5, 0, "stand", WHITE, 3.8, fine=1)
    P.figure(b, 0, -7, 0.4, 0.6, "stand", CORAL, 5.6, fine=1)
    b.lathe((-14, -7.6, 0.4), [(0.7, 0), (0.5, 0.5), (0.7, 1.0), (0.5, 1.5), (0.7, 2.0)], STEEL, 8)
    B.egg(b, (-14, -7.6, 3.4), np.array((0, 0.9, 0)), np.array((0, 0, 1.1)), np.array((2.3, 0, 0.3)), CORAL, 9, 8, shade=1.0)
    b.bar((-12.4, -7.6, 3.9), (-11.4, -7.6, 5.6), 0.6, CORAL, 6)
    b.bar((-11.5, -7.6, 5.7), (-10.3, -7.6, 5.2), 0.45, WHITE, 6)


def snack_trailer(b):
    """A silver trailer with round ends that sells hot food, stools and a string of lamps"""
    pad(b, 44, 24, 0.35, (0.48, 0.42, 0.34), r=3)
    x = np.linspace(-13, 13, 13)
    k = np.sqrt(np.maximum(1 - (np.abs(x) / 13.4) ** 5, 0))
    a = np.linspace(0, math.tau, 13)
    S = np.array([[(x[j], 4.5 + 4.6 * k[j] * np.sign(math.cos(q)) * abs(math.cos(q)) ** 0.55, 7.6 + 5.6 * k[j] * np.sign(math.sin(q)) * abs(math.sin(q)) ** 0.55) for j in range(13)] for q in a])
    B.sheet(b, S, (0.62, 0.64, 0.64), away=np.array((0, 4.5, 7.6)), rough=0.22, metal=0.7, shade=1.0)
    for e in (-1, 1):
        P.wheel(b, at, e * 2.2, 0.0, 1.9, 1.9, 0.9)
    b.bar((13, 4.5, 3), (18, 4.5, 2.6), 0.35, DARK, 5)
    b.bar((18, 4.5, 0.4), (18, 4.5, 3.4), 0.4, STEEL, 6)
    shop_inside(b, -8.6, 5.6, -0.7, 6.8, 11.2, (CORAL, WHITE, GOLD, TEAL, ORANGE))
    slab(b, -9.6, 6.6, -4.0, 0, 6.0, 6.6, (0.62, 0.42, 0.22), pattern=3)
    slab(b, -9.7, 6.7, -4.15, -4.0, 5.5, 6.7, WHITE)
    for i in range(4):                                                 # buns on a tray, bottles
        B.egg(b, (-7.6 + 1.5 * i, -3.2, 7.1), np.array((0, 0.42, 0)), np.array((0, 0, 0.4)), np.array((0.62, 0, 0)), (0.76, 0.44, 0.16), 5, 6, shade=1.2)
        if i < 3:
            b.lathe((2.6 + 0.9 * i, -3.2, 6.6), [(0.3, 0), (0.3, 0.9), (0.08, 1.4), (0, 1.4)], (RED, GOLD, WHITE)[i], 6)
    b.quad([(-9, -5, 13.4), (6, -5, 13.4), (6, 0, 11.4), (-9, 0, 11.4)], RED, shade=1.0)
    b.quad([(-9, 0, 11.3), (6, 0, 11.3), (6, -5, 13.3), (-9, -5, 13.3)], WHITE, shade=0.8)
    seller(b, 0.8, -1.9, 6.6, CORAL, P.BROWN[2])
    for i in range(3):                                                 # what it sells, big on the roof: a bun with a sausage
        c = ((0.72, 0.42, 0.16), (0.62, 0.14, 0.07), (0.72, 0.42, 0.16))[i]
        B.egg(b, (0, 4.5 + 1.5 * (i - 1), 15.0 + (0.8 if i == 1 else 0)), np.array((0, 1.3, 0)), np.array((0, 0, 1.3)), np.array((6.0 if i == 1 else 5.0, 0, 0)), c, 7, 8, shade=1.0)
    p = [np.array((-5 + 10 * t, 4.5 + 0.5 * math.sin(t * 25), 17.2)) for t in np.linspace(0, 1, 15)]
    for u, v in zip(p, p[1:]):
        b.bar(u, v, 0.28, GOLD, 4, shade=1.0)
    for x_ in (-19, 19):
        b.bar((x_, -8, 0.4), (x_, -8, 13), 0.35, WOOD, 5)
    P_ = [(-19 + 38 * t, -8, 13 - 9 * t * (1 - t)) for t in np.linspace(0, 1, 8)]
    for u, v in zip(P_, P_[1:]):
        b.bar(u, v, 0.09, DARK, 3)
        b.ball(np.array(v) - (0, 0, 0.5), 0.5, (1.3, 0.95, 0.5), 5, pattern=255)
    for i, c in enumerate((TEAL, WHITE)):
        P.figure(b, -7.4 + 11 * i, -6.4 - 0.8 * (i % 2), 0.4, math.pi / 2, "stand", c, 5.4)
    P.table(b, 14.6, -4, 0.4, TEAL, WHITE, True, 10, 5)


def look_out(b):
    """A round terrace with a rail and two big glasses to look over the sea, sun sails above"""
    b.lathe((0, 1, 0), [(12.2, 0), (12.2, 1.0), (11.2, 1.0), (11.2, 2.0), (10.2, 2.0), (10.2, 3.0), (0, 3.0)], CREAM, 26, smooth=False, pattern=3)
    a = np.linspace(-0.2, math.pi + 0.2, 13)
    f = lambda q, z: (9.6 * math.cos(q), 1 + 9.6 * math.sin(q), z)
    for q, w in zip(a, a[1:]):
        for z in (5.0, 7.0):
            b.bar(f(q, z), f(w, z), 0.22, TEAL, 4)
        b.bar(f(q, 3), f(q, 7.1), 0.28, WHITE, 4)
    for x, d in ((-4, -0.5), (4.4, 0.4)):
        b.lathe((x, -4.4, 3), [(0.9, 0), (0.4, 0.5), (0.35, 3.4)], STEEL, 8)
        v = np.array((math.sin(d), -math.cos(d), 0.12))
        for e in (-0.55, 0.55):
            c = np.array((x, -4.4, 7.1)) + e * np.array((math.cos(d), math.sin(d), 0))
            b.bar(c - v * 1.5, c + v * 1.6, 0.55, CORAL if x < 0 else TEAL, 8)
            disc(b, c + v * 1.62, v, 0.45, (0.05, 0.10, 0.12), 8, rough=0.05, coat=1.0)
    P.figure(b, -4, -2.2, 3, DOWN, "stand", GOLD, 5, fine=1)
    P.figure(b, 6.4, 3, 3, 2.4, "stand", WHITE, 5.2, fine=1)
    m = [(-9, 6, 3), (9, 6, 3), (0, -7.4, 3)]
    for (x, y, z), h in zip(m, (17, 20, 13)):
        b.bar((x, y, z), (x * 1.05, y * 1.05, h), 0.4, WHITE, 6)
    A, E, F = (np.array((x * 1.05, y * 1.05, h - 0.5)) for (x, y, z), h in zip(m, (17, 20, 13)))
    n = 6                                                              # the sail hangs a little
    g = lambda i, j: A + (E - A) * i / n + (F - A) * j / n - (0, 0, 9 * (i / n) * (j / n) + 5 * (1 - (i + j) / n) * (i + j) / n)
    for i in range(n):
        for j in range(n - i):
            T = np.array([g(i, j), g(i + 1, j), g(i, j + 1)])
            for s_ in (1, -1):
                N = np.cross(T[1] - T[0], T[2] - T[0])
                b.add(T[::s_], np.tile(N * s_, (3, 1)), [(0, 1, 2)], ORANGE if (i + j) % 2 else (0.86, 0.55, 0.22), shade=1.0)
            if i + j < n - 1:
                T = np.array([g(i + 1, j), g(i + 1, j + 1), g(i, j + 1)])
                for s_ in (1, -1):
                    N = np.cross(T[1] - T[0], T[2] - T[0])
                    b.add(T[::s_], np.tile(N * s_, (3, 1)), [(0, 1, 2)], ORANGE if (i + j) % 2 else (0.86, 0.55, 0.22), shade=1.0)
    for x in (-11.4, 11.4):
        P.bush(b, (x, -5.6, 1), 1.8)


def flower_stall(b):
    """A green wooden stall full of flowers in steps, a three-wheeled bicycle with a box beside it"""
    slab(b, -11, 9, 3, 9, 0, 15, (0.10, 0.24, 0.17), pattern=3)
    slab(b, -9.6, 7.6, 2.7, 3.0, 1, 12.6, (0.62, 0.44, 0.24), pattern=3, shade=1.2)
    C.paint(b, [(-12, -4.6, 12), (10, -4.6, 12), (10, 3, 15.6), (-12, 3, 15.6)], GOLD, (0, 9), (0, 1), id=6, shade=1.0)
    C.paint(b, [(-12, -4.6, 10.8), (10, -4.6, 10.8), (10, -4.6, 12), (-12, -4.6, 12)], GOLD, (0, 9), (0, 1), id=6, shade=1.0)
    slab(b, -11.6, 9.6, 2.6, 9.6, 15, 16.2, WHITE, shade=1.0)
    P.fins(b, at, -1, 2.6, 15, 20, 3, 2.2, 1.0, CORAL, 0.8)
    for x in (-11.4, 9.4):
        b.bar((x, -4, 0), (x, -4, 12), 0.25, WHITE, 4)
    for k in range(3):
        slab(b, -10, 5, -5.4 + 2.4 * k, -3.0 + 2.4 * k, 0, 1.0 + 1.9 * k, WOOD, pattern=3)
        for i in range(6):
            p = (-8.8 + 2.6 * i, -4.2 + 2.4 * k, 1.0 + 1.9 * k)
            b.lathe(p, [(0.6, 0), (0.85, 1.3), (0, 1.2)], (WHITE, TEAL, STEEL)[(i + k) % 3], 6)
            b.ball((p[0], p[1], p[2] + 1.9), 1.15, (CORAL, GOLD, WHITE, (0.80, 0.10, 0.06), ORANGE)[(i * 2 + k) % 5], 6, bumps=0.15, pattern=21, shade=1.0)
            if k == 0:
                b.ball((p[0], p[1], p[2] + 1.2), 0.95, P.LEAF[1], 5)
    P.figure(b, 7.2, -0.6, 0, DOWN, "stand", TEAL, 5.6, fine=1)
    P.figure(b, 2, -8.4, 0, math.pi / 2, "stand", WHITE, 5.4, fine=1)
    slab(b, 14, 19, -4.4, 0.4, 1.8, 5.0, CORAL)
    for i in range(3):
        P.flowers(b, (15 + 1.6 * i, -2, 5.4), 1.2, (WHITE, GOLD, CORAL)[i], 3)
    for x, y in ((16.5, -4.8), (16.5, 0.8), (24, -2)):
        for q in (-1, 1):
            disc(b, np.array((x, y, 1.9)), (0, q, 0), 1.9, DARK, 9)
            disc(b, np.array((x, y + 0.03 * q, 1.9)), (0, q, 0), 1.55, CREAM, 9)
    for u, v in (((19, -2, 3), (21.6, -2, 2.6)), ((21.6, -2, 2.6), (24, -2, 1.9)), ((21.6, -2, 2.6), (22.2, -2, 5.2)), ((19, -2, 4), (19.4, -2, 6.2))):
        b.bar(u, v, 0.24, TEAL, 5)
    slab(b, 21.6, 23, -2.5, -1.5, 5.2, 5.6, DARK)
    b.bar((19.4, -3.4, 6.2), (19.4, -0.6, 6.2), 0.2, STEEL, 4)


ROW1 = [("ice van", food_van), ("orange bar", orange_bar), ("hut of the guards", guard), ("boards and shower", board_rack), ("bus stop", bus_stop), ("cafe", cafe), ("scooters to hire", scooters), ("boat on wheels", boat_trailer), ("palms with a bench", palm_island),
        ("skate wave", half_pipe), ("old car, palm", cruiser_stop), ("shell fountain", shell_fountain), ("fruit cart", fruit_cart), ("clock", clock_column), ("striped tents", cabanas), ("strong people", strong_beach), ("playground", playground), ("hot food trailer", snack_trailer), ("look-out", look_out), ("flower stall", flower_stall)]


# ---- row 2: whole houses and gardens
def house(deep):
    """A frame whose front stands so that house and terrace lie around the middle"""
    return lambda u, d, z: (u, d + deep, z)


def small_palms(b, *spots, crown=0.27, fine=0.6):
    for x, y, h in spots:
        P.palm(b, (x, y, 0.3), h, b.rng, crown, fine, b.rng.uniform(0, 6.28), 0.08)


def hotel_drum(b):
    pad(b, 66, 40, 0.4, TILE, r=5)
    P.hotel(b, house(0), -29, 29, 3, CORAL, WHITE, 3, "drum", (8, 8), 18.5, 9.0, 8.0, TEAL, False, True, 3)
    small_palms(b, (30.5, -13, 41))


def hotel_wave(b):
    pad(b, 58, 38, 0.4, (0.62, 0.48, 0.36), r=5)
    P.hotel(b, house(0), -25, 25, 2, MINT, WHITE, 8, "wave", (10, 4), 18, 9.5, 8.6, ORANGE, False, True, 7)
    small_palms(b, (-26.5, -14, 22))


def hotel_corner(b):
    """The aqua one with an upright sign; cars stand before it"""
    pad(b, 62, 38, 0.4, (0.60, 0.55, 0.48), r=4)
    f = lambda u, d, z: (u * 0.8, d * 0.72 - 2, z * 0.75)
    P.hotel(b, f, -34, 30, 3, AQUA, WHITE, 12, "blade", (14, 5), 25, 11.5, 10, CORAL, False, False, 6)
    P.auto(b, (-14, -13, 0.4), 0.06, WHITE, "open", 1, 1.15)
    P.auto(b, (6, -13.4, 0.4), 0.0, TEAL, "coupe", 1, 1.15)
    P.figure(b, 20, -10, 0.4, DOWN, "stand", CORAL, fine=1)
    P.figure(b, 23, -9, 0.4, math.pi, "stand", WHITE, fine=1)
    small_palms(b, (-28, -12, 40))


def flats(b):
    """A high white house with bent balconies, a garden with a small pool at its foot"""
    pad(b, 54, 38, 0.5, LAWN, wave=0.03, pattern=21)
    P.tower(b, at, 2, -1, 36, 18, 54, P.BALCONY, WHITE, 4, "bow", (9, 6.4), 5)
    slab(b, -9, 13, -6.5, 0, 0.5, 7.0, (0.05, 0.12, 0.14), rough=0.06, coat=1.0)
    slab(b, -11, 15, -9, 2, 7.0, 8.2, WHITE, shade=1.0)
    for x in (-9.6, 13.6):
        b.bar((x, -8.2, 0.5), (x, -8.2, 7.2), 0.5, WHITE, 6)
    Q = P.outline(-24, -10, -15, -7, (3.4,) * 4, 4)
    P.prism(b, at, P.grown(Q, 1.0), 0.4, 0.9, CREAM)
    P.top(b, at, Q, 0.95, (0.05, 0.40, 0.44), pattern=60, id=32 * P.POOL, rough=0.1)
    P.lounger(b, -20, -5, math.pi / 2, CORAL, 0.6, True)
    P.lounger(b, -15.4, -5, math.pi / 2, WHITE, 0.6, False)
    P.bed(b, at, P.outline(-6, 0, -16, -13, (1.4,) * 4, 3), 1.8, 6)
    P.bed(b, at, P.outline(5, 22, -16, -13, (1.4,) * 4, 3), 1.8, 10)
    small_palms(b, (-23, 2, 34), (23, -8, 28))
    P.figure(b, 3, -11.5, 0.5, DOWN, "walk", GOLD, fine=1)


def glass_house(b):
    """A slim tower of blue glass on a plinth of shops"""
    pad(b, 44, 34, 0.5, TILE, r=6)
    slab(b, -18, 18, -5, 14, 0.5, 9, (0.06, 0.14, 0.16), rough=0.06, coat=1.0)
    for i in range(7):
        slab(b, -18.4 + 6 * i, -17.6 + 6 * i, -5.5, -4.8, 0.5, 9, WHITE)
    slab(b, -20, 20, -8, 15, 9, 10.4, WHITE, shade=1.0)
    for i in range(6):
        C.paint(b, [(-17.4 + 6 * i, -8.6, 6.2), (-12.6 + 6 * i, -8.6, 6.2), (-12.6 + 6 * i, -5.3, 8.4), (-17.4 + 6 * i, -5.3, 8.4)], CORAL if i % 2 else TEAL, (0, 4), (0, 1), id=6, shade=1.0)
    for x in (-15, -8, 9, 16):
        P.bush(b, (x, -6, 11), 1.9)
    P.tower(b, lambda u, d, z: (u, d, z + 10.4), 1, -2, 22, 15, 37, P.GLASS, (0.06, 0.28, 0.40), 9, "crown", (6, 5.6), 5)
    P.bench(b, -9, -12.4, DOWN, TEAL)
    P.figure(b, -9.6, -12.8, 0.8, DOWN, "sit", WHITE, fine=1)
    P.figure(b, 7, -12, 0.5, 0, "walk", CORAL, fine=1)
    small_palms(b, (17, -12.6, 19))


def roadside_motel(b):
    pad(b, 76, 38, 0.35, (0.24, 0.25, 0.27), r=3)
    f = lambda u, d, z: (u * 0.80 - 4, d * 0.62 + 2, z * 0.82 + 0.3)
    P.motel(b, f, -22, 44)
    P.pole_sign(b, -30, -8, DOWN - 0.25, 34, CORAL, TEAL, 7, 0.9)
    for i, (c, k) in enumerate(((AQUA, "cruiser"), (WHITE, "van"), (ORANGE, "open"))):
        P.auto(b, (-8 + 16 * i, -11, 0.4), math.pi / 2 + 0.12 * i, c, k, 1, 1.1, False)
        for e in (-4, 4):
            slab(b, -8 + 16 * i + e - 0.2, -8 + 16 * i + e + 0.2, -16, -7, 0.38, 0.42, WHITE)
    P.bed(b, lambda u, d, z: (u - 30, d - 12, z + 0.3), P.outline(-5, 5, -3, 3, (2.8,) * 4, 4), 1.6, 9, CREAM)
    P.figure(b, 32, -8, 0.4, 2.6, "walk", GOLD, fine=1)


def round_diner(b):
    """The long low diner, its guests outside, an old car waits"""
    pad(b, 62, 38, 0.35, (0.46, 0.44, 0.41), r=5)
    P.diner(b, lambda u, d, z: (u * 0.98 + 3, d * 0.72 - 1, z * 0.72 + 0.3), -26, 22, AQUA)
    P.auto(b, (-10, -13, 0.4), math.pi - 0.05, RED, "cruiser", 1, 1.25, False)
    P.table(b, 14, -12, 0.4, CORAL, WHITE, True, 10.5, 5)
    P.table(b, 24, -11, 0.4, TEAL, WHITE, True, 10.5, 5)
    P.figure(b, 3, -9.6, 0.4, 0.4, "walk", WHITE, 5.4, fine=1)
    small_palms(b, (-28, -4, 24))


def white_villa(b):
    pad(b, 72, 40, 0.5, LAWN, wave=0.03, pattern=21)
    P.villa(b, lambda u, d, z: (u - 6, d * 0.86 + 1, z + 0.5), 36, b.rng, PEACH)
    Q = P.outline(-20, 6, -15, -8, (1.2,) * 4, 3)
    P.prism(b, at, P.grown(Q, 1.6), 0.4, 1.0, CREAM)
    P.top(b, at, Q, 1.05, (0.05, 0.40, 0.44), pattern=60, id=32 * P.POOL, rough=0.1)
    P.shade(b, (12, -11, 0.5), 11, 7, GOLD, WHITE, 8, 0.1)
    P.lounger(b, 10, -13, math.pi / 2, TEAL, 0.6, True)
    P.lounger(b, 15, -13, math.pi / 2, WHITE, 0.6, False)
    slab(b, 19, 31, 0, 14, 0.5, 8.4, WHITE)                             # the garage, its car before it
    slab(b, 20.4, 29.6, -0.2, 0, 0.6, 7, (0.45, 0.30, 0.17), pattern=3)
    slab(b, 18, 32, -2, 15, 8.4, 9.4, TEAL, shade=1.0)
    slab(b, 20, 30, -16, 0, 0.5, 0.62, TILE)
    P.auto(b, (25, -8, 0.6), DOWN + 0.05, (0.86, 0.50, 0.02), "wedge", 1, 1.15, False)
    small_palms(b, (-30, -7, 43), (-27, 6, 22))


def pond(b):
    """A low park: a pond with a small bridge, birds, a path, benches"""
    pad(b, 84, 39, 0.5, LAWN, wave=0.05, pattern=21)
    t = np.linspace(0, math.tau, 29)[:-1]
    Q = np.stack([(20 + 3 * np.sin(2 * t + 1)) * np.cos(t) - 5, (9 + 2 * np.sin(3 * t)) * np.sin(t) + 1], 1)
    P.prism(b, at, P.grown(Q, 1.0), 0.4, 0.8, SAND)
    P.top(b, at, Q, 0.85, (0.03, 0.26, 0.28), pattern=60, id=32 * P.POOL + 3, rough=0.1)
    x = np.linspace(-1, 1, 11)                                         # the bridge
    z = 1.0 + 4.6 * np.cos(x * math.pi / 2)
    for i in range(10):
        a, e = -5 + 24 * x[i], -5 + 24 * x[i + 1]
        b.quad([(a, -1.6, z[i]), (e, -1.6, z[i + 1]), (e, 2.6, z[i + 1]), (a, 2.6, z[i])], WOOD, pattern=3, shade=1.0)
        for y in (-1.6, 2.6):
            b.quad([(a, y, z[i] - 0.8), (e, y, z[i + 1] - 0.8), (e, y, z[i + 1] + 0.1), (a, y, z[i] + 0.1)][::1 if y < 0 else -1], CORAL, shade=1.0)
            b.bar((a, y, z[i] + 3.2), (e, y, z[i + 1] + 3.2), 0.28, CORAL, 5)
            b.bar((a, y, z[i]), (a, y, z[i] + 3.3), 0.24, CORAL, 4)
    P.figure(b, -6, 0.6, 5.6, 0, "walk", WHITE, fine=1)
    for i in range(12):
        a = i * 2.4
        b.lathe((-5 + 15 * math.cos(a) * (0.7 + 0.03 * i), 1 + 6.4 * math.sin(a), 0.9), [(1.4, 0), (0, 0.06)], (0.16, 0.36, 0.08), 7)
    for u, v, s in ((-23, -4, 0.62), (12.5, 6.4, 0.55), (-17, -8.4, 0.5)):
        B.tuft(b, (u, v, 0.6), b.rng, 7 * s, 14)
    P.bench(b, 27, -9, DOWN - 0.3, TEAL)
    P.bench(b, -32, -9.4, DOWN + 0.3, CORAL)
    P.figure(b, 28, -9.4, 0.8, DOWN - 0.3, "sit", GOLD, fine=1)
    P.figure(b, 9, -14, 0.5, 0, "run", TEAL, fine=1)
    for x_, y, s in ((-34, 5, 6.5), (33, 5, 7.5), (24, 10, 5), (-26, 11, 5)):
        b.bar((x_, y, 0), (x_, y, s * 1.2), 0.9, (0.34, 0.23, 0.14), 6)
        for k in range(3):
            a = 2.1 * k + x_
            b.ball((x_ + s * 0.45 * math.cos(a), y + s * 0.45 * math.sin(a), s * (1.35 + 0.18 * k)), s * 0.72, np.array(P.LEAF[k]) * 1.1, 8, bumps=0.22, pattern=21, rough=0.9, shade=1.0)
    for x_ in (-20, -8, 18, 36):
        P.flowers(b, (x_, -14 + (x_ % 5), 0.6), 1.8, (0.86, 0.50, 0.05) if x_ % 4 else (0.80, 0.14, 0.07), 5)


def pool_garden(b):
    """A pool in the shape of a bean with a jump tower, tents and sunshades"""
    pad(b, 78, 38, 0.6, (0.66, 0.54, 0.40), r=7)
    t = np.linspace(0, math.tau, 33)[:-1]
    Q = np.stack([22 * np.cos(t) - 6, (8.6 + 2.6 * np.cos(2 * t + 0.6)) * np.sin(t) - 3 + 2.4 * np.cos(t)], 1)
    P.prism(b, at, P.grown(Q, 1.5), 0.5, 1.1, WHITE)
    P.top(b, at, Q, 1.15, (0.05, 0.42, 0.46), pattern=60, id=32 * P.POOL + 7, rough=0.1)
    for y in (3.6, 9.4):                                                # the jump tower
        b.bar((20, y, 0.6), (20, y, 15.5), 0.6, WHITE, 6)
        b.bar((25, y, 0.6), (21, y, 14.5), 0.35, CORAL, 5)
    slab(b, 10, 22, 3.4, 9.6, 14, 14.8, WHITE)
    slab(b, 9.8, 10.4, 3.4, 9.6, 13.8, 15, CORAL)
    slab(b, 10, 22, 4.6, 8.4, 7.2, 7.9, WHITE)
    for y in (3.6, 9.4):
        b.bar((13, y, 18), (22, y, 18), 0.22, TEAL, 4)
        for x in (13, 17.5, 22):
            b.bar((x, y, 14.8), (x, y, 18), 0.22, TEAL, 4)
    for i in range(9):
        b.bar((24.8 - 0.44 * i, 4.4, 1.4 + 1.45 * i), (24.8 - 0.44 * i, 8.6, 1.4 + 1.45 * i), 0.2, STEEL, 4)
    P.figure(b, 12.2, 6.4, 14.8, math.pi, "stand", CORAL, 5.2, fine=1)
    for i, x in enumerate((-33, -24, -14, 4)):
        P.lounger(b, x, 12.6 if i else 5, -math.pi / 2, (CORAL, TEAL, WHITE, GOLD)[i], 0.65, i % 2 == 0)
    for x, y, c in ((-28.5, 12, CORAL), (-1, 13, TEAL), (28, -9, GOLD)):
        P.shade(b, (x, y, 0.6), 13, 8.5, c, WHITE, 10, 0.05)
    P.table(b, 32, -2, 0.6, CORAL, WHITE, True, 11, 5)
    P.figure(b, -20, -14, 0.6, 0.2, "walk", WHITE, fine=1)
    B.ball(b, (-10, -5, 2.3), 1.3, (CORAL, WHITE, TEAL, WHITE, GOLD, WHITE))
    small_palms(b, (-35, -8, 20), (35, 12, 21))


def court(b):
    """Two baskets, players, a low stand for lookers-on"""
    pad(b, 72, 38, 0.4, (0.10, 0.34, 0.38), CREAM, 3, pattern=0, rough=0.7)
    line = lambda x0, x1, y0, y1, c=WHITE: slab(b, x0, x1, y0, y1, 0.42, 0.50, c)
    slab(b, -30, 30, -15, 9, 0.40, 0.46, (0.70, 0.27, 0.13), rough=0.7)
    for y in (-15, 8.6):
        line(-30, 30, y, y + 0.5)
    for x in (-30, -0.2, 29.6):
        line(x, x + 0.5, -15, 9)
    a = np.linspace(0, math.tau, 21)
    for u, v in zip(a, a[1:]):
        b.quad([(q * math.cos(w), -3 + q * math.sin(w), 0.52) for q, w in ((4.6, u), (5.1, u), (5.1, v), (4.6, v))], WHITE)
    for e in (-1, 1):
        slab(b, *sorted((e * 30, e * 20)), -7, 1, 0.47, 0.51, TEAL)
        b.bar((e * 32, -3, 0.4), (e * 32, -3, 11), 0.6, WHITE, 8)
        b.bar((e * 32, -3, 11), (e * 28.6, -3, 13), 0.45, WHITE, 6)
        slab(b, *sorted((e * 28.6, e * 28.1)), -6.2, 0.2, 11.4, 15.8, WHITE)
        slab(b, *sorted((e * 28.05, e * 28.0)), -4.2, -1.8, 12, 13.8, CORAL)
        for u, v in zip(a[::2], a[2::2]):
            c = lambda w, r_, z_: (e * 26.7 + r_ * math.cos(w), -3 + r_ * math.sin(w), z_)
            b.bar(c(u, 1.25, 12), c(v, 1.25, 12), 0.18, ORANGE, 4)
            b.bar(c(u, 1.2, 12), c(v, 0.75, 9.8), 0.07, WHITE, 3)
    for x, y, d, how, c in ((-6, -5, 0.2, "run", CORAL), (4, -1, math.pi, "run", WHITE), (15, -6, 0.3, "stand", CORAL), (20, 1, -2.6, "stand", WHITE), (-18, 2, 0, "run", WHITE)):
        P.figure(b, x, y, 0.46, d, how, c, 5.8, NAVY, fine=1)
    b.ball((-4, -5.8, 2.4), 0.75, ORANGE, 9)
    for i in range(3):
        slab(b, -24, 24, 10.6 + 2.2 * i, 12.8 + 2.2 * i, 0.4, 2.0 + 1.9 * i, (CREAM, AQUA, CREAM)[i])
    for i in range(9):
        P.figure(b, -21 + 5.1 * i, 11.6 + 2.2 * (i % 3), 2.2 + 1.9 * (i % 3), DOWN, "sit", None, 5)
    for x in (-33.6, 33.6):
        P.lamp(b, x, 15, 0, 22)


def boat_yard(b):
    """A big white yacht stands on wooden legs and gets new paint, a lifting frame over it"""
    pad(b, 82, 36, 0.4, (0.42, 0.42, 0.42), r=4)
    P.yacht(b, (0, 1, 6.6), 0, 58, NAVY, 3, 1)
    for x in (-22, -11, 0, 11, 20):
        slab(b, x - 1, x + 1, -3.4, 5.4, 0.4, 6.2, WOOD, pattern=3)
        for e in (-1, 1):
            b.bar((x, 1 + e * 9, 0.4), (x, 1 + e * 4.4, 9), 0.4, (0.45, 0.30, 0.17), 5)
    for x in (-16, 16):
        for y in (-13, 15):
            slab(b, x - 1.1, x + 1.1, y - 1.1, y + 1.1, 2.6, 37, TEAL, shade=1.0)
            P.wheel(b, at, x - 2, y, 1.6, 1.6, 1.2)
            P.wheel(b, at, x + 2, y, 1.6, 1.6, 1.2)
            slab(b, x - 4, x + 4, y - 0.8, y + 0.8, 2.2, 3.2, TEAL)
        slab(b, x - 1.2, x + 1.2, -14, 16, 37, 39.4, TEAL, shade=1.0)
        for y in (-8, 10):
            b.bar((x, y, 37), (x, y * 0.6 + 0.4, 12), 0.22, DARK, 4)
    for y in (-13, 15):
        slab(b, -17, 17, y - 0.9, y + 0.9, 35, 37, WHITE, shade=1.0)
    for x in (-34, -29):                                               # a painter on a scaffold
        for y in (-11, -7):
            b.bar((x, y, 0.4), (x, y, 11), 0.25, STEEL, 4)
    slab(b, -35, -28, -11.6, -6.4, 7, 7.5, WOOD)
    P.figure(b, -31, -9, 7.5, 0.3, "stand", WHITE, fine=1)
    for i in range(4):
        b.lathe((30 + 2.6 * (i % 2), -11 + 2.8 * (i // 2), 0.4), [(1.1, 0), (1.1, 2.6), (0, 2.6)], (CORAL, WHITE, TEAL, GOLD)[i], 9)
    P.figure(b, 25, -10, 0.4, math.pi, "walk", ORANGE, fine=1)


def crane_site(b):
    """A new house grows, a crane turns above it"""
    pad(b, 72, 38, 0.5, (0.46, 0.35, 0.23), None, wave=0.03)
    for f in range(4):
        z, w = 0.5 + 8.4 * f, (34, 34, 34, 22)[f]
        for x in np.linspace(-12, -12 + w, 5 if w > 30 else 4):
            for y in (-1, 13):
                slab(b, x - 0.7, x + 0.7, y - 0.7, y + 0.7, z, z + 7.6, (0.62, 0.58, 0.52))
        slab(b, -14, -10 + w, -3, 15, z + 7.6, z + 8.4, (0.70, 0.66, 0.59), shade=1.0)
        if f < 2:
            slab(b, -11, -11 + 13 + 8 * (1 - f), 0, 1, z, z + 7.6, (0.56, 0.27, 0.15), pattern=3)
        for x in np.linspace(-13.4, -11 + w, 6):
            b.bar((x, -2.8, z + 8.4), (x, -2.8, z + 11.4), 0.16, ORANGE, 3)
        b.bar((-13.4, -2.8, z + 11.2), (-11 + w, -2.8, z + 11.2), 0.18, ORANGE, 3)
    P.figure(b, 4, -1, 25.7, DOWN, "stand", ORANGE, fine=1)
    P.figure(b, -8, -1.6, 8.9, 0, "walk", GOLD, fine=1)
    m, r_ = np.array((-23, 6)), 1.5                                     # the crane: a frame of bars
    for e in (-1, 1):
        for q in (-1, 1):
            b.bar((*(m + (e * r_, q * r_)), 0.5), (*(m + (e * r_, q * r_)), 53), 0.28, GOLD, 4, shade=1.0)
    for i in range(13):
        z, k = 0.5 + 4 * i, 1 if i % 2 else -1
        for y in (-r_, r_):
            b.bar((m[0] - k * r_, m[1] + y, z), (m[0] + k * r_, m[1] + y, z + 4), 0.17, GOLD, 3, shade=1.0)
    slab(b, -27, -19, 2, 10, 0.4, 2.6, (0.62, 0.58, 0.52))
    slab(b, -25, -21, 3, 6.5, 50, 53.6, WHITE, shade=1.0)
    slab(b, -24.8, -21.2, 2.9, 3, 51, 53, (0.05, 0.12, 0.14), rough=0.06, coat=1.0)
    for y in (4.8, 7.2):
        b.bar((-35, y, 54), (31, y, 54), 0.26, GOLD, 4, shade=1.0)
    b.bar((-33, 6, 56.4), (29, 6, 56.4), 0.26, GOLD, 4, shade=1.0)
    for i in range(20):
        x = -35 + 3.3 * i
        for y in (4.8, 7.2):
            b.bar((x, y, 54), (x + 1.65, 6, 56.4), 0.13, GOLD, 3, shade=1.0)
            b.bar((x + 1.65, 6, 56.4), (x + 3.3, y, 54), 0.13, GOLD, 3, shade=1.0)
    b.bar((-23, 6, 53), (-23, 6, 61), 0.4, GOLD, 4)
    b.bar((-23, 6, 61), (14, 6, 56.4), 0.14, DARK, 3)
    b.bar((-23, 6, 61), (-34, 6, 56.4), 0.14, DARK, 3)
    slab(b, -35, -30, 4.4, 7.6, 49.6, 54, (0.45, 0.43, 0.40))
    b.bar((19, 6, 54), (19, 6, 43), 0.12, DARK, 3)
    slab(b, 13, 25, 5, 7, 40.6, 41.6, STEEL)
    for x in (14, 24):
        b.bar((x, 6, 41.6), (19, 6, 43.4), 0.1, DARK, 3)
    for i in range(12):                                                # a fence with a striped bar, sand, pipes
        slab(b, -33 + 5.4 * i, -28.2 + 5.4 * i, -14.6, -14.2, 2, 4.6, CORAL if i % 2 else WHITE)
        b.bar((-33 + 5.4 * i, -14.4, 0.4), (-33 + 5.4 * i, -14.4, 5.2), 0.3, WOOD, 4)
    b.lathe((28, 4, 0.4), [(7, 0), (3.4, 3.4), (0, 5.2)], SAND, 12, pattern=33, id=0)
    for i, (y, z) in enumerate(((-9, 1.6), (-6.4, 1.6), (-7.7, 3.7))):
        b.bar((-6, y, z), (10, y, z), 1.2, (0.60, 0.58, 0.54), 10)
        disc(b, np.array((-6.05, y, z)), (-1, 0, 0), 0.8, DARK, 8)


def painted_house(b):
    """A house with a big picture on its wall and a little market before it"""
    pad(b, 54, 38, 0.4, TILE, r=4)
    P.mural(b, lambda u, d, z: (u, d + 2, z * 0.82 + 0.3), -23, 23, 15, 45, CREAM)
    b.lathe((13, 10, 37), [(4.6, 0.4), (4.6, 7), (5, 7), (0, 10.4)], WOOD, 14, pattern=3)      # a tank for water on the roof
    for i in range(4):
        b.bar((13 + 3 * math.cos(1.57 * i), 10 + 3 * math.sin(1.57 * i), 36), (13 + 3 * math.cos(1.57 * i), 10 + 3 * math.sin(1.57 * i), 38.4), 0.4, DARK, 4)
    for i, (x, c) in enumerate(((-17, TEAL), (0, GOLD), (17, CORAL))):
        slab(b, x - 5, x + 5, -11, -7, 0.4, 3.6, WOOD, pattern=3)
        for u in (-5, 5):
            b.bar((x + u, -11.4, 0.4), (x + u, -11.4, 9), 0.25, WHITE, 4)
            b.bar((x + u, -5.4, 0.4), (x + u, -5.4, 11), 0.25, WHITE, 4)
        C.paint(b, [(x - 6, -13, 8.6), (x + 6, -13, 8.6), (x + 6, -5, 11.4), (x - 6, -5, 11.4)], c, (0, 6), (0, 1), id=6, shade=1.0)
        C.paint(b, [(x - 6, -13, 7.4), (x + 6, -13, 7.4), (x + 6, -13, 8.6), (x - 6, -13, 8.6)], c, (0, 6), (0, 1), id=6, shade=1.0)
        for k in range(8):
            b.ball((x - 4 + 1.14 * k, -9.8 + 1.2 * (k % 2), 4.1), 0.75, (ORANGE, GOLD, (0.16, 0.38, 0.06), CORAL)[(k // 2 + i) % 4], 5)
        P.figure(b, x + 1, -5.8, 0.4, DOWN, "stand", None, 5.6, fine=1)
        P.figure(b, x + 7, -14.5 + 2 * (i % 2), 0.4, 2.0, "stand", None, 5.2, fine=1)


def grove(b):
    """Sand, tall palms, a hammock, somebody plays with a kite"""
    pad(b, 74, 38, 0.5, SAND, None, wave=0.06, pattern=33, id=0)
    small_palms(b, (-27, 4, 44), (-20, -3, 33), (-6, 9, 52), (3, 2, 38), (17, 7, 47), (26, -1, 30), crown=0.27, fine=0.75)
    a, e = np.array((-20, -3, 7)), np.array((3, 2, 7.5))
    t = np.linspace(0.14, 0.86, 9)
    q = np.array([a + (e - a) * k - (0, 0, 15 * k * (1 - k)) for k in t])
    w = 2.4 * np.sin(math.pi * np.linspace(0.06, 0.94, 9))
    for i in range(8):
        for z0, z1, f0, f1 in ((0, 0.9, 0.35, 1),):
            for s in (-1, 1):
                b.quad([q[i] + (0, s * w[i] * f0, z0), q[i + 1] + (0, s * w[i + 1] * f0, z0), q[i + 1] + (0, s * w[i + 1], z1), q[i] + (0, s * w[i], z1)], CORAL if i % 2 else WHITE)
        b.quad([q[i] + (0, -w[i] * 0.35, 0), q[i + 1] + (0, -w[i + 1] * 0.35, 0), q[i + 1] + (0, w[i + 1] * 0.35, 0), q[i] + (0, w[i] * 0.35, 0)], TEAL)
    b.bar(a, q[0], 0.14, WHITE, 3)
    b.bar(q[-1], e, 0.14, WHITE, 3)
    P.shade(b, (15, -9, 0.5), 13, 10, TEAL, WHITE, 10, 0.12)
    P.lounger(b, 12, -11, math.pi / 2 + 0.2, GOLD, 0.6, True)
    P.lounger(b, 18, -11, math.pi / 2 - 0.1, CORAL, 0.6, False)
    P.figure(b, 31, -8, 0.5, math.pi - 0.4, "run", CORAL, fine=1)
    P.figure(b, -31, -9, 0.5, 0.4, "stand", TEAL, fine=1)
    B.ball(b, (-26, -10, 1.9), 1.5, (CORAL, WHITE, GOLD, WHITE, TEAL, WHITE))
    for x, y, k in ((-33, 6, 5), (32, 6, 6), (8, 12, 5), (-13, 12, 4)):
        P.fan_palm(b, (x, y, 0.5), k + 2, b.rng, 9)
    for x, y in ((-10, -12), (24, -13), (-34, -3)):
        B.tuft(b, (x, y, 0.4), b.rng, 5, 12)


def petrol(b):
    """Old petrol station: a roof with round ends on two posts, pumps, a small shop"""
    pad(b, 70, 38, 0.4, (0.50, 0.49, 0.47), r=5)
    Q = P.outline(-22, 18, -14, 1, (7,) * 4, 6)
    P.prism(b, at, Q, 17, 20, WHITE, rough=0.4, shade=1.0)
    for z, c in ((17.5, CORAL), (18.7, TEAL)):
        P.rim(b, at, Q, z, 0.6, 0.35, c, under=False)
    b.add([(-2, -6.5, 16.98)] + [(*q, 16.98) for q in Q], np.tile((0, 0, -1.0), (len(Q) + 1, 1)), [(0, 1 + (i + 1) % len(Q), 1 + i) for i in range(len(Q))], CREAM, shade=0.8)
    for x in (-12, 8):
        b.lathe((x, -6.5, 0.4), [(1.6, 0), (1.3, 1), (1.3, 14.6), (3.6, 16.6)], WHITE, 12)
        slab(b, x - 5, x + 5, -8.4, -4.6, 0.4, 1.1, CREAM)
        for u in (-3.4, 3.4):
            slab(b, x + u - 1, x + u + 1, -7.4, -5.6, 1.1, 6.4, CORAL if x < 0 else TEAL, rough=0.3)
            slab(b, x + u - 0.7, x + u + 0.7, -7.5, -7.4, 4.2, 5.8, WHITE)
            b.ball((x + u, -6.5, 7.4), 1.05, (1.15, 1.0, 0.75), 8, shade=1.0)
    P.shell(b, at, P.outline(-24, 14, 5, 16, (4, 4, 0, 0), 4), 0.4, 11, P.VILLA, WHITE, 6, (7, 10.6))
    P.rim(b, at, P.outline(-24, 14, 5, 16, (4, 4, 0, 0), 4), 11, 2.6, 1.0, TEAL)
    P.top(b, at, P.outline(-24, 14, 5, 16, (4, 4, 0, 0), 4), 13, CREAM)
    P.fins(b, at, -5, 6, 11, 29, 3, 2.4, 3, CORAL, 0.9)
    P.auto(b, (-4, -12, 0.4), 0.0, YELLOW, "coupe", 1, 1.15, False)
    P.figure(b, -9.4, -10.5, 0.4, 0.2, "stand", TEAL, 5.4, fine=1)
    slab(b, 25, 27, -2, 0, 0.4, 31, WHITE)                              # a sign: a drop on a disc
    disc(b, np.array((26, -2.6, 34)), (0, -1, 0), 6.2, TEAL, 22, shade=1.0)
    disc(b, np.array((26, -2.7, 34)), (0, -1, 0), 5.2, WHITE, 22, shade=1.0)
    disc(b, np.array((26, -2.2, 34)), (0, 1, 0), 6.2, TEAL, 22, shade=1.0)
    disc(b, np.array((26, -2.8, 33)), (0, -1, 0), 2.3, CORAL, 16, shade=1.0)
    b.add([(24, -2.8, 34), (28, -2.8, 34), (26, -2.8, 38)], np.tile((0, -1.0, 0), (3, 1)), [(0, 1, 2)], CORAL, shade=1.0)
    P.bed(b, lambda u, d, z: (u + 26, d - 2, z + 0.3), P.outline(-5, 5, -4, 4, (3,) * 4, 4), 1.6, 9, CREAM)
    small_palms(b, (-31, -4, 32))


def big_wheel(b):
    """A small fair wheel with round cabins"""
    pad(b, 60, 34, 0.5, (0.56, 0.42, 0.27), r=6)
    c, R = np.array((0, 3, 32.0)), 23.0
    at_ = lambda a, r_, y: c + (r_ * math.cos(a), y, r_ * math.sin(a))
    n = 14
    for i in range(n):
        a, e = i * math.tau / n, (i + 1) * math.tau / n
        for y in (-2, 2):
            b.bar(at_(a, R, y), at_(e, R, y), 0.42, WHITE, 5, shade=1.0)
            b.bar(at_(a, R * 0.82, y), at_(e, R * 0.82, y), 0.26, TEAL, 4, shade=1.0)
            b.bar(at_(a, 1.5, y), at_(a, R, y), 0.22, WHITE, 4, shade=1.0)
        b.bar(at_(a, R, -2), at_(a, R, 2), 0.3, GOLD, 5)
        q = at_(a, R, 0) - (0, 0, 2.8)
        col = (CORAL, TEAL, GOLD, AQUA)[i % 4]
        b.lathe(q - (0, 0, 1.5), [(0.4, 0), (1.9, 0.6), (2.1, 1.7), (0, 1.7)], col, 8, shade=1.0)
        b.lathe(q + (0, 0, 1.6), [(2.4, 0), (1.5, 0.9), (0, 1.2)], WHITE if i % 2 else col, 8, shade=1.0)
        for s in (-1.5, 1.5):
            b.bar(q + (s, 0, 0), q + (s, 0, 1.7), 0.15, WHITE, 3)
    for y in (-3.6, 3.6):
        for x in (-13, 13):
            b.bar((x, 3 + y * 1.7, 0.5), (0, 3 + y, 32), 0.75, CORAL, 7, shade=1.0)
        disc(b, c + (0, y * 1.12, 0), (0, y, 0), 2.6, GOLD, 16)
    b.bar(c - (0, 4, 0), c + (0, 4, 0), 1.3, WHITE, 10)
    slab(b, -10, 10, -5, 11, 0.5, 2.2, WHITE)
    slab(b, -10.4, 10.4, -5.4, -5, 1.4, 2.4, TEAL)
    for i in range(3):
        slab(b, -4, 4, -8 + i, -5, 0.5, 1.0 + 0.55 * i, CREAM)
    b.lathe((21, -4, 0.5), [(4, 0), (4, 6.4), (4.8, 6.4), (4.8, 7.2), (3, 9), (0, 12)], CORAL, 10, smooth=False)      # the house for tickets
    slab(b, 18.6, 23.4, -8.1, -7.4, 3.4, 6, (0.05, 0.10, 0.12), rough=0.06, coat=1.0)
    for i in range(5):
        P.figure(b, 12 - 5 * i, -10 - (i % 2), 0.5, 0.2 if i else 1.2, "stand", None, 4.2 if i == 2 else 5.4, fine=1)
    small_palms(b, (-25, -5, 24))


def sun_stage(b):
    """A low open-air stage in the shape of a rising sun, steps to sit on"""
    pad(b, 70, 38, 0.5, LAWN, wave=0.04, pattern=21)
    P.prism(b, at, P.outline(-17, 17, 1, 14, (6, 6, 1, 1), 4), 0.4, 3, WOOD, pattern=3)
    g = np.linspace(0, math.pi, 14)
    for i in range(13):
        c = (ORANGE, GOLD, CREAM)[i % 3]
        f = lambda a, r_, y, k=1.0: (r_ * math.cos(a), y, 3 + r_ * 1.1 * math.sin(a))
        b.quad([f(g[i], 15.5, 5), f(g[i], 6, 13), f(g[i + 1], 6, 13), f(g[i + 1], 15.5, 5)], c, shade=1.0)
        b.quad([f(g[i], 15.6, 5), f(g[i + 1], 15.6, 5), f(g[i + 1], 6.1, 13.4), f(g[i], 6.1, 13.4)], WHITE, shade=1.0)
        b.quad([f(g[i], 15.4, 4.9), f(g[i + 1], 15.4, 4.9), f(g[i + 1], 16.9, 4.9), f(g[i], 16.9, 4.9)], CORAL, shade=1.0)
        b.add([(0, 13, 3), f(g[i], 6.2, 13), f(g[i + 1], 6.2, 13)], np.tile((0, -1, 0), (3, 1)), [(0, 1, 2)], CORAL, shade=1.0)
    for x, c in ((-6, WHITE), (0, TEAL), (7, GOLD)):
        P.figure(b, x, 6.5, 3, DOWN, "stand", c, 5.6, fine=1)
    b.bar((0, 5, 3), (0, 5, 7.2), 0.12, DARK, 4)
    b.ball((0, 5, 7.4), 0.35, DARK, 5)
    for x in (-13, 13):
        slab(b, x - 2, x + 2, 2.4, 5, 3, 9.4, DARK)
        for z in (4.8, 7.6):
            disc(b, np.array((x, 2.3, z)), (0, -1, 0), 1.2, (0.22, 0.22, 0.23), 12)
    for k in range(2):
        for i in range(8):
            x = -22 + 6.3 * i + 2 * k
            slab(b, x - 2.6, x + 2.6, -13 + 5.4 * k, -11.6 + 5.4 * k, 0.5, 2.2, WHITE if (i + k) % 2 else CREAM)
            if (i * 3 + k) % 4 < 2:
                P.figure(b, x, -12.2 + 5.4 * k, 1.3, math.pi / 2, "sit", None, 5)
    small_palms(b, (-28, 5, 23), (28, 4, 22))
    P.bed(b, lambda u, d, z: (u - 26, d - 6, z + 0.4), P.outline(-4, 4, -2.6, 2.6, (2.4,) * 4, 3), 1.4, 7)


ROW2 = [("coral hotel", hotel_drum), ("pond with bridge", pond), ("white flats", flats), ("motel", roadside_motel), ("pool garden", pool_garden), ("building site", crane_site), ("diner", round_diner), ("glass tower", glass_house), ("ball court", court), ("mint hotel", hotel_wave),
        ("palm grove", grove), ("painted house", painted_house), ("villa", white_villa), ("petrol station", petrol), ("big wheel", big_wheel), ("sun stage", sun_stage), ("boat yard", boat_yard), ("aqua hotel", hotel_corner)]


def pieces(night=False):
    out, P.ROUND = [], 7
    for ring, row in enumerate((ROW0, ROW1, ROW2)):
        for i, (name, make) in enumerate(row):
            b = Builder(120, np.array(P.SKY) * 1.30, np.array(P.GROUND) * 2.0, 100 * ring + i + 1)
            make(b)
            out.append(dict(name=name, ring=ring, b=b, lamps=[]))
    P.ROUND = 0
    return out