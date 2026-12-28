"""What stands close around the board on the beach: toys and shells at the paper, then umbrellas, boats and stalls, then bungalows, the bar, the pool, palms.

Every piece stands on z = 0 around its own middle and looks to -y. In H (the own directions of a thing) u = to the front (-y), v = to the right (+x)."""
import math

import numpy as np

import place_beach as P
from build3d import Builder
from place_beach import BLUE, CORAL, MINT, NAVY, OLD, RED, SAND, SUN, WHITE, WOOD, land, planks, sheet

SKY, GROUND = (0.36, 0.50, 0.66), (0.34, 0.27, 0.17)
TEAL, PEACH, CREAM, LEAF, LAWN, DECK, STONE, DARK, WATER = (0.03, 0.36, 0.40), (0.86, 0.45, 0.24), (0.84, 0.74, 0.54), (0.10, 0.27, 0.04), (0.13, 0.30, 0.045), (0.50, 0.36, 0.22), (0.50, 0.46, 0.40), (0.03, 0.05, 0.07), (0.02, 0.44, 0.50)
STRAW = (0.80, 0.53, 0.21)                                         # from near a roof of leaves looks darker than those far away
SKINS, HAIRS = ((0.62, 0.36, 0.22), (0.40, 0.21, 0.115), (0.72, 0.46, 0.31), (0.19, 0.095, 0.055)), ((0.05, 0.03, 0.02), (0.30, 0.15, 0.05), (0.62, 0.42, 0.14), (0.02, 0.018, 0.018))
WET = tuple(np.array(SAND) * (1.06, 0.98, 0.90))
glass, shiny, matt = dict(rough=0.08, coat=1.0), dict(rough=0.25, coat=0.8), dict(rough=0.85)


def B(seed):
    return Builder(120, SKY, GROUND, seed)


def H(b, x=0.0, y=0.0, z=0.0, turn=0.0):
    return P.Here(b, (x, y, z), turn - math.pi / 2)


def free(x, y):
    """Dry sand only"""
    return P.out(x, y) < -20


# ---- shapes
def put(b, t, at=(0, 0, 0), scale=1.0, turn=0.0, back=0.0, side=0.0):
    """Sets what was built in t into b: smaller, leaned back, leaned to the side, turned"""
    v, i, size = t.mesh()
    v = v.copy()
    q, n = v["pos"][:, :3] / 32767.0 * size, v["normal"][:, :3] / 127.0
    c, s = math.cos(-back), math.sin(-back)
    A = np.array([(1, 0, 0), (0, c, -s), (0, s, c)])
    c, s = math.cos(side), math.sin(side)
    A = np.array([(c, 0, s), (0, 1, 0), (-s, 0, c)]) @ A
    c, s = math.cos(turn), math.sin(turn)
    A = np.array([(c, -s, 0), (s, c, 0), (0, 0, 1)]) @ A
    v["pos"][:, :3] = np.round(np.clip((q * scale @ A.T + np.asarray(at)) / b.extent, -1, 1) * 32767)
    v["normal"][:, :3] = np.round(n @ A.T * 127)
    b.v.append(v)
    b.i.append(np.asarray(i, np.int64).reshape(-1, 3) + b.n)
    b.n += len(v)


def beam(b, a, e, wide, thick, color, **k):
    """A board from a to e; its wide side lies level"""
    a, e = np.asarray(a, float), np.asarray(e, float)
    d = e - a
    n = np.cross(d, (0, 0, 1.0))
    n = n / np.linalg.norm(n) if np.linalg.norm(n) > 1e-6 else np.array((1.0, 0, 0))
    m = np.cross(n, d / np.linalg.norm(d)) * thick / 2
    n = n * wide / 2
    C = [a - n - m, a + n - m, a + n + m, a - n + m]
    D = [q + d for q in C]
    for i in range(4):
        j = (i + 1) % 4
        b.quad([C[j], C[i], D[i], D[j]][::-1], color, **k)
    b.quad(C, color, **k)
    b.quad(D[::-1], color, **k)


def patch(b, x, y, rx, ry, high, color, n=26, wild=0.10, **k):
    """Lawn or sand that lies on the ground, with an uneven edge that runs out thin"""
    a, r = np.linspace(0, 2 * math.pi, n + 1), b.rng
    rim = 1 + wild * np.sin(3 * a + r.uniform(0, 6)) + wild * 0.7 * np.sin(5 * a + r.uniform(0, 6)) + wild * 0.4 * np.sin(8 * a + r.uniform(0, 6))
    rim /= rim.max()
    q, z = np.array((0.001, 0.55, 0.92, 1.0))[:, None], np.array((1.0, 1.0, 0.8, 0.0))[:, None] * high
    sheet(b, np.stack([x + q * rim * rx * np.cos(a), y + q * rim * ry * np.sin(a), z + 0 * a], 2), color, up=True, shade=0.9, **dict(land, **k))


def tube(b, way, r, color, n=6, **k):
    """A bent bar along points; r may be one for every point"""
    w = np.asarray(way, float)
    t = np.gradient(w, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
    u = np.cross(t, (0.13, 0.31, 0.94))
    u /= np.linalg.norm(u, axis=1)[:, None]
    s, a = np.cross(t, u), np.linspace(0, 2 * math.pi, n + 1)
    N = np.cos(a)[None, :, None] * u[:, None] + np.sin(a)[None, :, None] * s[:, None]
    m, g = n + 1, np.arange((len(w)) * (n + 1)).reshape(len(w), n + 1)[:-1, :-1].ravel()
    b.add((w[:, None] + N * np.broadcast_to(r, len(w))[:, None, None]).reshape(-1, 3), N.reshape(-1, 3), np.concatenate([np.stack([g, g + 1, g + m + 1], 1), np.stack([g, g + m + 1, g + m], 1)]), color, **k)


def ring(b, at, r, thick, one, two=None, up=(0, 0, 1.0), n=16, m=6, **k):
    """A ring; up = the way through its hole. Two colours: four fields of the second"""
    up = np.asarray(up, float) / np.linalg.norm(up)
    u = np.cross(up, (0, 0, 1.0) if abs(up[2]) < 0.9 else (0, 1.0, 0))
    u /= np.linalg.norm(u)
    w, a, e = np.cross(up, u), np.linspace(0, 2 * math.pi, n + 1), np.linspace(0, 2 * math.pi, m + 1)
    d = np.cos(a)[:, None] * u + np.sin(a)[:, None] * w
    Q = np.asarray(at, float) + d[:, None] * (r + thick * np.cos(e))[None, :, None] + up * (thick * np.sin(e))[None, :, None]
    N = d[:, None] * np.cos(e)[None, :, None] + up * np.sin(e)[None, :, None]
    for i in range(n):
        g = np.arange(m)
        b.add(Q[i:i + 2].reshape(-1, 3), N[i:i + 2].reshape(-1, 3), np.concatenate([np.stack([g, g + 1, g + m + 2], 1), np.stack([g, g + m + 2, g + m + 1], 1)]), two if two is not None and i % 4 == 0 else one, **k)


def cloth(b, W, color, under=0.55, **k):
    """A sheet seen from both sides (n, m, 3); the lower side is darker"""
    W, c = np.asarray(W, float), np.asarray(color, float)
    k = dict(dict(rough=0.8, shade=1.0), **k)
    sheet(b, W, c, up=True, **k)
    sheet(b, W - (0, 0, 0.06), c * under, away=np.array((0, 0, 500.0)), **k)


def flag(b, p, high, wide, tall, one, two=None, pole=WHITE, r=0.16):
    """A pole with a flag that waves to the right"""
    p = np.asarray(p, float)
    b.bar(p, p + (0, 0, high), r, pole, 6, rough=0.4)
    b.ball(p + (0, 0, high), r * 2, SUN, 6)
    t = np.linspace(0, 1, 6)
    for j, c in enumerate((one, two or one)):
        W = np.array([[p + (q * wide, -0.10 * wide * math.sin(q * 6) * q, high - 0.3 - tall * (j + m) / 2 - 0.10 * tall * q) for m in (0, 1)] for q in t])
        sheet(b, W, c, away=p + (0, 50, high), rough=0.8, shade=1.0)


def umbrella(b, x, y, r, high, one, two, tilt=0.16, lean=0.0, k=10, z=0.0, thin=0.22, edge=True):
    """A sunshade of ten pieces in two colours, with an edge that hangs down"""
    d, n = np.array((math.cos(lean), math.sin(lean), 0)), np.array((-math.sin(lean), math.cos(lean), 0))
    up, side, p = np.array((0, 0, 1.0)) * math.cos(tilt) + d * math.sin(tilt), d * math.cos(tilt) - np.array((0, 0, 1.0)) * math.sin(tilt), np.array((x, y, z), float)
    top = p + (0, 0, high * 0.4) + up * high * 0.6
    b.bar(p, p + (0, 0, high * 0.42), thin, WHITE, 6, rough=0.4)
    b.bar(p + (0, 0, high * 0.4), top + up * 0.7, thin * 0.9, WHITE, 6, rough=0.4)
    b.ball(top + up * 0.7, thin * 1.8, one, 6)
    for i in range(k):
        g, e = np.linspace(i, i + 1, 3) * 2 * math.pi / k, np.array((0.01, 0.4, 0.75, 1.0))
        Q = top + (r * e)[:, None, None] * np.array((1, 0.965, 1))[None, :, None] * (np.cos(g)[None, :, None] * side + np.sin(g)[None, :, None] * n) - (r * 0.42 * e ** 1.7)[:, None, None] * up
        c = np.array(one if i % 2 else two)
        sheet(b, Q, c, away=top - up * r * 2, rough=0.75, shade=1.0)
        sheet(b, Q[::3] - up * 0.08, c * 0.6 + 0.02, away=top + up * r * 5, rough=0.9, shade=1.0)
        if edge:
            sheet(b, np.stack([Q[-1], Q[-1] - up * r * 0.12]), c * 0.9, away=top - up * r * 0.4, rough=0.8, shade=1.0)


def palm(b, x, y, tall, leaf, fine=7, lean=None, bow=0.18, leaves=11, nuts=3, z=0.0):
    """A coconut palm like those of the place, but with leaves as long as one likes"""
    r = b.rng
    a, p, t = r.uniform(0, 6.28) if lean is None else lean, np.array((x, y, z), float), np.linspace(0, 1, 7)
    way = p + np.stack([bow * tall * t ** 1.8 * math.cos(a), bow * tall * t ** 1.8 * math.sin(a), tall * t], 1)
    tube(b, way, tall * (0.013 + 0.010 * (1 - t) + 0.014 * np.exp(-t * 12)) + 0.18, np.array((0.36, 0.27, 0.18)) * r.uniform(0.85, 1.15), 7, pattern=33, id=4)
    top, V, N, C = way[-1], [], [], []
    for i in range(leaves):
        b0, old = a + i * 2.39996, i / leaves
        up = 1.05 - 1.2 * old + r.uniform(-0.12, 0.12)
        d, n, long = np.array((math.cos(b0), math.sin(b0), 0)), np.array((-math.sin(b0), math.cos(b0), 0)), leaf * r.uniform(0.9, 1.1)
        s, fall = (np.arange(fine) + 0.6) / fine, r.uniform(0.62, 0.85)
        spot = lambda q: top + long * (d * (q * math.cos(up * 0.75))[:, None] + np.outer(q * math.sin(up) - fall * q * q, (0, 0, 1)))
        A, E = spot(s - 0.6 / fine), spot(s + 0.6 / fine)
        T = (E - A) / np.linalg.norm(E - A, axis=1)[:, None]
        size = long * 0.36 * np.sin(math.pi * (0.10 + 0.86 * s)) ** 0.75
        green = np.array((0.150, 0.34, 0.030)) * (1 - 0.25 * old) + np.array((0.12, 0.07, 0.0)) * old * r.uniform(0.2, 1)
        for f in (-1, 1):
            w = T * 0.62 + f * n * 0.85 - np.array((0, 0, 1)) * (0.18 + 0.45 * old + 0.3 * s[:, None])
            V.append(np.stack([A, E, (A + E) / 2 + w / np.linalg.norm(w, axis=1)[:, None] * size[:, None]], 1).reshape(-1, 3))
            N.append(np.repeat((np.array((0, 0, 0.85)) + f * n * 0.40 + d * 0.25)[None], 3 * fine, 0))
            C.append((green * (r.uniform(0.75, 1.2, fine)[:, None, None] * np.array((0.62, 0.62, 1.25))[None, :, None])).reshape(-1, 3))
    V = np.vstack(V)
    V[:, 2] = np.maximum(V[:, 2], 0.3)
    b.add(V, np.vstack(N), np.arange(len(V)), np.vstack(C), rough=0.8, pattern=21, shade=0.9)
    for i in range(nuts):
        q = a + i * 2.1
        b.ball(top + leaf * np.array((0.07 * math.cos(q), 0.07 * math.sin(q), -0.05)), leaf * 0.055 + 0.1, (0.16, 0.13, 0.03) if i % 2 else (0.12, 0.20, 0.04), 6, rough=0.5)


def bush(b, x, y, r, color=LEAF, flowers=None, n=2, z=0.0, many=5):
    for i in range(n):
        a, s = b.rng.uniform(0, 6.28), r * (1 if i == 0 else b.rng.uniform(0.55, 0.8))
        q = np.array((x + (i > 0) * r * 0.7 * math.cos(a), y + (i > 0) * r * 0.45 * math.sin(a), z + s * 0.45))
        b.ball(q, s, np.array(color) * b.rng.uniform(0.8, 1.3), 9, bumps=0.22, squash=0.8, pattern=21, rough=0.9)
    for i in range(many if flowers else 0):
        a, e = -math.pi / 2 + b.rng.uniform(-1.3, 1.3), b.rng.uniform(0.2, 1.1)
        b.ball((x + r * 0.95 * math.cos(a) * math.cos(e), y + r * 0.95 * math.sin(a) * math.cos(e), z + r * 0.45 + r * 0.78 * math.sin(e)), r * 0.13 + 0.12, flowers, 5, rough=0.8, shade=1.0)


def tufts(b, spots, high=4.0, n=9):
    for x, y in spots:
        P.tuft(b, (x, y, 0), b.rng, high * b.rng.uniform(0.8, 1.25), n)


def person(b, x, y, turn=0.0, top=RED, low=BLUE, who=0, z=0.0, arms=None, sit=False, hat=None, size=1.0, legs=None, lying=False):
    """Someone 5 cm tall, looks to the front. arms = where the hands are ((u, v, z), (u, v, z)); sit = on something at z"""
    t = Builder(12, SKY, GROUND, 1)
    h, skin, hair = H(t), SKINS[who % 4], HAIRS[(who * 3 + 1) % 4]
    d = 2.05 if sit else 0.0
    for k, v in enumerate((-0.36, 0.36)):
        if sit:
            h.bar((0, v, 0.35), (1.35, v * 1.2, 0.5), 0.27, skin, 5)
            h.bar((1.35, v * 1.2, 0.5), (1.75, v * 1.2, -1.2 if sit == "chair" else 0.2), 0.22, skin, 5)
        else:
            foot = (0.1, v * 1.15, 0.0) if legs is None else legs[k]
            h.bar(foot, (0, v, 2.35), 0.24, skin, 5)
    t.lathe((0, 0, -d), [(0.5, 1.95), (0.70, 2.15), (0.60, 2.75)], low, 7, squash=0.72, shade=0.9)
    t.lathe((0, 0, -d), [(0.58, 2.7), (0.62, 3.2), (0.74, 3.75), (0.24, 4.05), (0.2, 4.3)], top, 7, squash=0.68, shade=0.95)
    for k, v in enumerate((-1, 1)):
        hand = (0.35, v * 1.05, 2.3) if arms is None else arms[k]
        should = np.array((0, v * 0.78, 3.72))
        elbow = (should + hand) / 2 + (-0.12, v * 0.30, -0.12)
        for a, e in ((should, elbow), (elbow, np.array(hand))):
            h.bar(a - (0, 0, d), e - (0, 0, d), 0.19, skin, 5)
    t.ball((0, -0.04, 4.72 - d), 0.60, skin, 8, shade=1.0)
    t.lathe((0, 0.10, 4.72 - d), [(0.66, -0.12), (0.62, 0.30), (0.36, 0.60), (0.01, 0.70)], hair, 8, shade=1.0)
    if hat:
        t.lathe((0, 0, 4.98 - d), [(1.15, 0.0), (0.62, 0.12), (0.52, 0.55), (0.01, 0.68)], hat, 9, shade=1.0)
    put(b, t, (x, y, z), size, turn, back=math.pi / 2 if lying else 0.0)


def lounger(b, x, y, turn=0.0, color=BLUE, z=0.0):
    """A long chair; one looks to the front from it"""
    h = H(b, x, y, z, turn)
    beam(b, h(3.4, 0, 1.25), h(-0.6, 0, 1.25), 2.5, 0.32, color, rough=0.9)
    beam(b, h(-0.6, 0, 1.25), h(-2.7, 0, 3.1), 2.5, 0.32, color, rough=0.9)
    beam(b, h(-1.75, 0, 2.60), h(-2.45, 0, 3.20), 2.0, 0.30, WHITE, rough=0.9)
    for v in (-1.3, 1.3):
        beam(b, h(3.5, v, 1.2), h(-2.6, v, 1.2), 0.22, 0.4, WOOD)
        for u in (3.2, -2.3):
            h.bar((u, v, 0), (u, v, 1.3), 0.17, WOOD, 4)


def window(h, u, v, z, wide, high, trim=WHITE, shut=None, box=False, front=True):
    """A window in a wall that looks to the front (or, front = False, to the side: then v is the wall, u along it)"""
    a, e = ((0.35, wide), (0.5, wide - 0.7)) if front else ((wide, 0.35), (wide - 0.7, 0.5))
    h.box(u, v, z, (a[0], a[1], high), trim)
    h.box(u, v, z + 0.35, (e[0], e[1], high - 0.7), DARK, **glass)
    if front:
        h.box(u + 0.2, v, z + 0.35, (0.2, 0.28, high - 0.7), trim)
        for f in (-1, 1) if shut else ():
            h.box(u + 0.12, v + f * (wide * 0.75 + 0.1), z, (0.3, wide * 0.42, high), shut, **planks)
        if box:
            h.box(u + 0.6, v, z - 0.75, (0.9, wide, 0.7), WOOD)
            for i in range(3):
                h.b.ball(h(u + 0.65, v + (i - 1) * wide * 0.3, z + 0.1), 0.42, (CORAL, SUN, WHITE)[i], 5, shade=1.0)


def door(h, u, v, z, color, trim=WHITE, wide=4.0, high=7.4):
    h.box(u, v, z, (0.5, wide + 1.0, high + 0.5), trim)
    h.box(u + 0.15, v, z, (0.5, wide, high), color, **planks)
    h.box(u + 0.25, v, z + high * 0.52, (0.42, wide * 0.6, high * 0.32), DARK, **glass)
    h.b.ball(h(u + 0.55, v + wide * 0.36, z + high * 0.42), 0.24, SUN, 5, rough=0.3)


def gable(h, u, v, z, deep, wide, high, color, wall, front=False, over=1.4, thick=0.5, **k):
    """A roof with two sides over a house of deep x wide. front = its gable looks to the front, else a side of it"""
    b, k = h.b, dict(dict(pattern=33, id=3, rough=0.7), **k)
    a, e = (wide, deep) if front else (deep, wide)                  # a = across the ridge
    f = (lambda p, q, zz: h(u + q, v + p, z + zz)) if front else (lambda p, q, zz: h(u + p, v + q, z + zz))
    x, y, s = a / 2 + over, e / 2 + over, high * 2 / a
    for i in (-1, 1):
        lo, top = -over * s, high
        Q = [f(i * x, -y, lo), f(i * x, y, lo), f(0, y, top), f(0, -y, top)]
        inside = f(0, 0, 0)
        for d, c in ((thick, 1.0), (0, 0.45)):
            R = [q + (0, 0, d) for q in Q]
            n = np.cross(R[1] - R[0], R[3] - R[0])
            good = (n @ (R[0] - inside) > 0) == (d > 0)
            b.quad(R if good else R[::-1], np.array(color) * c, shade=1.0 if d else 0.6, **k)
        for g, j in ((0, 1), (1, 2), (3, 0)):
            b.quad([Q[g], Q[j], Q[j] + (0, 0, thick), Q[g] + (0, 0, thick)], np.array(WHITE) * 0.95, rough=0.7, shade=1.0)
        T = [f(-a / 2, i * e / 2, 0), f(a / 2, i * e / 2, 0), f(0, i * e / 2, high)]
        out = f(0, i, 0) - f(0, 0, 0)
        b.add(T, np.tile(out, (3, 1)), [(0, 1, 2)], wall, shade=1.0, **planks)


def rail(b, dots, high, color=WHITE, r=0.18, two=True, posts=True):
    q = [np.asarray(p, float) for p in dots]
    for p in q if posts else ():
        b.bar(p, p + (0, 0, high + 0.15), r * 1.25, color, 5, rough=0.5)
    for a, e in zip(q, q[1:]):
        for z in (high, high * 0.5) if two else (high,):
            b.bar(a + (0, 0, z), e + (0, 0, z), r, color, 5, rough=0.5)


def between(a, e, n):
    return [np.asarray(a, float) * (1 - t) + np.asarray(e, float) * t for t in np.linspace(0, 1, n)]


def awning(b, x, y, z, wide, out, one, two, drop=1.6, n=8):
    """Striped cloth over the front of a stall: from (x, y, z) to the front"""
    for i in range(n):
        x0, x1 = x - wide / 2 + wide * i / n, x - wide / 2 + wide * (i + 1) / n
        c = one if i % 2 else two
        cloth(b, [[(x0, y, z), (x1, y, z)], [(x0, y - out, z - drop), (x1, y - out, z - drop)]], c)
        m = (x0 + x1) / 2
        b.add([(x0, y - out, z - drop), (x1, y - out, z - drop), (x1 - 0.1, y - out, z - drop - 0.7), (m, y - out, z - drop - 1.1), (x0 + 0.1, y - out, z - drop - 0.7)], np.tile((0, -1, 0.2), (5, 1)), [(0, 1, 2), (0, 2, 3), (0, 3, 4)], c, shade=1.0, rough=0.8)


def crate(b, x, y, turn, size=(3.6, 2.6, 2.0), fill=None, z=0.0, n=5, r=0.55, wood=DECK):
    h = H(b, x, y, z, turn)
    h.box(0, 0, 0, (size[1], size[0], size[2]), wood, **planks)
    if fill:
        for i in range(n):
            a = i * 2.4
            b.ball(h(size[1] * 0.27 * math.sin(a), size[0] * (i / (n - 1) - 0.5) * 0.72, size[2] + r * 0.35), r, fill if i % 3 else np.array(fill) * 0.75, 6, rough=0.45)


def barrel(b, x, y, r=1.5, high=3.8, color=WOOD, z=0.0):
    b.lathe((x, y, z), [(r * 0.82, 0), (r, high * 0.3), (r, high * 0.7), (r * 0.82, high), (0.01, high + 0.01)], color, 10, pattern=33, id=4)
    for q in (0.22, 0.75):
        b.lathe((x, y, z + high * q), [(r * 1.02, 0), (r * 1.02, high * 0.08)], (0.20, 0.20, 0.21), 10, rough=0.5)


def board(b, p, turn, long, one, two, lean=0.16, back=None):
    """A surfboard that stands"""
    c, s = math.cos(turn - math.pi / 2), math.sin(turn - math.pi / 2)
    V, W = np.array((-s, c, 0)), np.array((-c * math.sin(lean), -s * math.sin(lean), math.cos(lean)))
    paint = lambda x, t: np.where(((np.abs(x) < 0.45) & (t > -0.45) | (t < -0.62))[..., None], np.array(two), np.array(one))
    P.egg(b, np.asarray(p, float) + W * long * 0.48, V * long * 0.135, np.cross(V, W) * long * 0.024, W * long / 2, paint, 10, 10, sharp=True, rough=0.2, coat=0.9, shade=1.0)


def lantern(b, x, y, high, color=NAVY, z=0.0, r=0.8):
    b.bar((x, y, z), (x, y, z + high), 0.26, color, 6, rough=0.4)
    b.cylinder((x, y, z), 0.6, 0.8, color, 7)
    b.ball((x, y, z + high + r * 0.7), r, (1.25, 1.05, 0.72), 8, pattern=255)
    b.cone((x, y, z + high + r * 1.35), r * 0.9, r * 0.7, color, 7)


def bulbs(b, a, e, sag, n=8):
    a, e, t = np.asarray(a, float), np.asarray(e, float), np.linspace(0, 1, n + 1)
    w = a + np.outer(t, e - a) - np.outer(4 * sag * t * (1 - t), (0, 0, 1))
    tube(b, w, 0.07, (0.1, 0.1, 0.1), 3)
    for i in range(1, n):
        b.ball(w[i] - (0, 0, 0.35), 0.34, (1.6, 1.05, 0.5) if i % 2 else (1.3, 0.55, 0.3), 5, pattern=255)


def ball(b, p, size, colors=(RED, WHITE, SUN, WHITE, BLUE, WHITE)):
    """A ball for the beach, plainer than that of the place"""
    t, x, z = np.linspace(-math.pi / 2, math.pi / 2, 7), np.array((0.8, 0.0, 0.6)), np.array((-0.6, 0.0, 0.8))
    for i, c in enumerate(colors):
        g = np.linspace(i, i + 1, 3) * math.pi / 3
        N = np.cos(t)[:, None, None] * (np.cos(g)[None, :, None] * x + np.sin(g)[None, :, None] * np.array((0, 1.0, 0))) + np.sin(t)[:, None, None] * z
        sheet(b, np.asarray(p) + size * N, c, away=np.asarray(p), rough=0.25, coat=0.8, shade=0.95)


# ---- row 0: small things at the paper
def bucket():
    """Bucket and spade"""
    b = B(1)
    b.lathe((-1.2, 0, 0), [(1.7, 0), (2.35, 4.4), (2.6, 4.5), (2.6, 4.9), (2.3, 4.9), (2.2, 4.3), (0.01, 4.6)], np.array(BLUE) * 1.15, 20, **shiny)
    b.lathe((-1.2, 0, 1.6), [(1.97, 0), (2.17, 1.3)], SUN, 20, **shiny)
    b.ball((-1.2, 0, 4.3), 2.15, SAND, 12, squash=0.45, bumps=0.1, **land)
    a = np.linspace(0, math.pi, 12)
    tube(b, np.stack([-1.2 + 2.5 * np.cos(a), -0.5 - 1.9 * np.sin(a), 4.6 - 1.3 * np.sin(a)], 1), 0.16, WHITE, 5, rough=0.4)
    tube(b, [(3.0, 0.4, 0.6), (3.3, 0.7, 3.2), (3.6, 1.0, 6.0)], 0.30, RED, 7, **shiny)
    tube(b, [(2.7, 1.0, 6.2), (3.6, 1.05, 6.35), (4.5, 1.0, 6.2)], 0.33, RED, 7, **shiny)
    sheet(b, [[(2.95 + q * 1.15, 0.35 - 0.3 * q * q, 2.4 - j * 2.6 - 0.2 * q * q) for q in (-1, -0.5, 0, 0.5, 1)] for j in (0, 0.5, 1)], RED, away=(3, 9, 1), **shiny)
    b.ball((3.0, 0.1, 0), 1.9, SAND, 12, squash=0.4, bumps=0.12, **land)
    b.ball((-3.9, -1.4, 0), 1.2, SAND, 10, squash=0.35, bumps=0.12, **land)
    return b


def starfish(b, x, y, z, size, color, tilt=0.0, turn=0.0, m=30, dots=True):
    a = np.linspace(0, 2 * math.pi, m + 1)
    k = np.abs(((a * 5 / (2 * math.pi)) % 1) - 0.5) * 2
    rim = 0.34 + 0.66 * k ** 1.7
    q = np.array((0.001, 0.35, 0.7, 0.93, 1.0))[:, None]
    t = B(3)
    S = np.stack([size * q * rim * np.cos(a), size * q * rim * np.sin(a), size * (0.27 * (1 - q ** 2.2) * (0.35 + 0.65 * (1 - rim * q)) + 0.02)], 2)
    c = np.array(color) * (0.85 + 0.35 * (1 - q))[..., None]
    sheet(t, S, np.broadcast_to(c, S.shape), up=True, pattern=3, rough=0.7, shade=1.0)
    for i in range(5):
        for r in (0.30, 0.55, 0.78) if dots else ():
            w = i * 2 * math.pi / 5
            t.ball((size * r * math.cos(w), size * r * math.sin(w), size * 0.27 * (1 - r ** 2.2) * (0.35 + 0.65 * (1 - r)) + 0.05), size * 0.045 * (1.4 - r), (0.92, 0.62, 0.36), 5)
    put(b, t, (x, y, z), 1.0, turn, back=tilt)


def stars():
    b = B(2)
    P.crag(b, (1.0, 1.2, 0), 2.3, b.rng, (0.40, 0.33, 0.26), 0.8)
    starfish(b, -0.7, -0.75, 1.5, 3.2, (0.86, 0.26, 0.05), -0.85, 0.2)
    starfish(b, 3.6, -1.6, 0.05, 1.7, (0.86, 0.55, 0.10), 0, 0.6, 20, False)
    for x, y in ((-4, -0.6), (-3.2, 1.6), (4.6, 0.9)):
        b.ball((x, y, 0.1), b.rng.uniform(0.35, 0.65), (0.55, 0.50, 0.44), 5, squash=0.6, rough=0.5)
    return b


def snail():
    """A big sea snail's shell"""
    b, t = B(4), B(1)
    out, tone, z, r = [], [], 0.0, 2.35
    for i in range(5):                                                # every turn of the shell is smaller
        for q, w, c in ((0.0, 0.80, (0.50, 0.22, 0.10)), (0.30, 1.0, (0.88, 0.66, 0.44)), (0.62, 0.97, (0.86, 0.60, 0.36)), (0.95, 0.72, (0.66, 0.34, 0.17))):
            out.append((r * w, z + q * r * 0.95))
            tone.append(c)
        z, r = z + r * 0.95, r * 0.70
    out.append((0.01, z + 0.3))
    tone.append((0.50, 0.22, 0.10))
    t.lathe((0, 0, 0), out, np.repeat(np.array(tone), 12, 0), 11, rough=0.3, coat=0.6, shade=1.0)
    t.ball((0, 0, 0.35), 2.0, (0.86, 0.60, 0.40), 8, squash=0.75, rough=0.3, coat=0.6, shade=1.0)
    for i in range(6):
        a = i * 2 * math.pi / 6
        t.cone((2.15 * math.cos(a), 2.15 * math.sin(a), 0.5), 0.42, 1.25, (0.90, 0.74, 0.54), 4, rough=0.3, coat=0.5)
    P.egg(t, (-1.0, -1.75, 0.2), np.array((1.0, -0.25, 0)), np.array((0, 0.45, 0.1)), np.array((0.35, 0, 2.0)), (0.82, 0.33, 0.20), 7, 8, rough=0.15, coat=1.0, shade=1.0)
    put(b, t, (-2.6, 0, 1.95), 0.95, 0.22, side=1.35)
    b.ball((-0.3, 0.3, -0.1), 3.6, SAND, 10, squash=0.20, **land)
    b.ball((3.6, -1.6, 0.2), 0.55, (0.55, 0.50, 0.44), 6, squash=0.6)
    return b

def fan():
    """Two fan shells and a pearl"""
    b = B(5)
    for x, y, size, back, turn, one, two in ((-0.8, 0.6, 4.3, 0.42, 0.15, (0.86, 0.52, 0.36), (0.88, 0.80, 0.68)), (3.4, -1.4, 2.2, 1.25, -0.5, (0.60, 0.30, 0.16), (0.86, 0.66, 0.44))):
        t, a, q = B(1), np.linspace(-1.15, 1.15, 19), np.array((0.05, 0.3, 0.65, 0.92, 1.0))[:, None]
        wave = np.where(np.arange(19) % 2, 1.0, 0.0)
        S = np.stack([size * q * np.sin(a) * (0.97 + 0.03 * wave), -size * (0.30 * np.sin(q * 2.6) * np.cos(a * 0.8) + 0.05 * wave * q), size * q * np.cos(a) * (0.96 + 0.05 * wave)], 2)
        sheet(t, S, np.where((np.arange(19) % 2 == 1)[None, :, None], two, one) * np.where(np.arange(5) == 2, 0.82, 1.0)[:, None, None], away=np.array((0, 3.0, 1.0)), rough=0.35, coat=0.5, shade=1.0)
        sheet(t, S + (0, 0.12, 0), np.full(S.shape, 0.75) * (1, 0.86, 0.76), away=np.array((0, -9, 1.0)), rough=0.3, shade=0.8)
        t.box((0, 0.1, -0.1), (size * 0.5, 0.35, size * 0.16), two)
        put(b, t, (x, y, 0.12), 1.0, turn, back=back)
    b.ball((-2.7, -2.1, 0.62), 0.66, (0.85, 0.82, 0.78), 12, rough=0.12, coat=1.0)
    b.ball((-0.6, 0.9, -0.1), 2.6, SAND, 12, squash=0.24, **land)
    return b


def beach_ball():
    b = B(6)
    t = Builder(12, SKY, GROUND, 1)
    P.ball(t, (0, 0, 0), 3.5)
    put(b, t, (0, 0, 3.45), 1.0, 0.5, side=0.35)
    b.ball((0.2, 0.3, 0), 3.0, SAND, 12, squash=0.10, **land)
    starfish(b, 4.4, -1.4, 0.02, 1.3, (0.80, 0.20, 0.06), 0, 0.3, 20, False)
    return b


def coconut():
    """A coconut to drink from, with a straw and a paper umbrella, and an opened half"""
    b, husk = B(7), (0.20, 0.115, 0.055)
    b.lathe((-1.4, 0.3, 0), [(0.9, 0), (2.2, 1.0), (2.65, 2.4), (2.35, 3.8), (1.75, 4.5), (1.55, 4.45), (1.3, 4.2), (0.01, 4.2)], husk, 16, pattern=3, rough=0.95)
    b.lathe((-1.4, 0.3, 4.42), [(1.80, 0), (1.74, 0.16), (1.35, 0.15), (1.3, -0.1)], (0.86, 0.84, 0.78), 16)
    b.lathe((-1.4, 0.3, 4.3), [(1.32, 0), (0.01, 0.01)], (0.72, 0.76, 0.70), 12, rough=0.1)
    tube(b, [(-1.0, 0.2, 3.6), (-0.3, -0.1, 6.3), (0.1, -0.2, 7.3), (1.2, -0.5, 7.9)], 0.20, RED, 6, **shiny)
    umbrella(b, -2.3, 0.2, 1.7, 7.4, SUN, CORAL, 0.35, 2.6, 8, 1.0, 0.07, False)
    t = B(8)
    t.lathe((0, 0, 0), [(0.01, -2.0), (1.3, -1.6), (2.05, -0.6), (2.2, 0.0)], husk, 14, pattern=3, rough=0.95)
    t.lathe((0, 0, 0), [(2.2, 0.0), (1.85, 0.05), (1.5, -0.7), (0.01, -1.3)], (0.88, 0.86, 0.80), 14, rough=0.4)
    put(b, t, (3.0, -0.9, 1.75), 1.0, 0.2, back=-1.0)
    return b


def flip_flops():
    """A pair, one leans on the other"""
    b = B(9)
    def one(t):
        a = np.linspace(0, 2 * math.pi, 21)
        x, y = (1.45 + 0.28 * np.sin(a)) * np.cos(a), 3.9 * np.sin(a)
        for z0, z1, c in ((0, 0.42, WHITE), (0.42, 0.85, (0.02, 0.30, 0.42))):
            sheet(t, np.stack([np.stack([x, y, 0 * a + z0], 1), np.stack([x, y, 0 * a + z1], 1)]), c, away=np.array((0, 0, 0.4)), rough=0.7)
        sheet(t, np.stack([np.stack([x * k, y * k, 0 * a + 0.85], 1) for k in (0.001, 0.8, 1.0)]), np.array([(0.04, 0.42, 0.50)] * 2 + [(0.02, 0.30, 0.42)])[:, None] * np.ones((1, 21, 1)), up=True, rough=0.85)
        for f in (-1, 1):
            tube(t, [(0, 2.1, 0.8), (f * 0.75, 1.3, 1.75), (f * 1.35, 0.1, 1.55), (f * 1.55, -1.0, 0.6)], (0.24, 0.32, 0.30, 0.24), SUN, 6, **shiny)
        for i in range(3):
            t.box((0, -1.2 - i * 0.7, 0.86), (1.7, 0.25, 0.05), SUN)
    for at, turn, back, side in (((-1.9, 0, 0), 0.35, 0, 0), ((1.6, 0.3, 1.35), -0.5, 0.0, -0.62)):
        t = Builder(12, SKY, GROUND, 1)
        one(t)
        put(b, t, at, 1.0, turn, back, side)
    return b


def crab():
    """A red crab lifts its claws"""
    b, c, dark = B(10), np.array((0.80, 0.10, 0.03)), (0.50, 0.05, 0.02)
    P.egg(b, (0, 0, 1.75), np.array((0, 1.55, 0)), np.array((0, 0, 1.0)), np.array((2.5, 0, 0)), c, 9, 10, rough=0.35, coat=0.6, shade=1.0)
    P.egg(b, (0, 0, 1.45), np.array((0, 1.5, 0)), np.array((0, 0, 0.8)), np.array((2.2, 0, 0)), (0.88, 0.52, 0.28), 6, 8, rough=0.5)
    for f in (-1, 1):
        for i in range(3):
            y, o = 0.6 - 0.75 * i + 0.4, 0.45 * (i - 1)
            tube(b, [(f * 1.8, y * 0.7, 1.6), (f * (3.1 + 0.15 * i), y - o * 0.2 + 0.3, 2.3), (f * 4.0, y + 0.5 - 0.3 * i, 0.9), (f * 4.3, y + 0.6 - 0.4 * i, 0.05)], (0.30, 0.27, 0.2, 0.07), c * 0.85, 4, **shiny)
        tube(b, [(f * 1.9, -0.9, 1.9), (f * 3.3, -1.6, 2.4), (f * 3.4, -1.9, 3.6)], (0.36, 0.40, 0.34), c, 5, **shiny)
        for k, (w, z) in enumerate(((0.55, 5.6), (-0.65, 5.3))):
            P.egg(b, (f * (3.35 + w * 0.6), -2.0, 4.6 + 0.1 * k), np.array((0, 0.62, 0)), np.array((0.55, 0, 0.0)), np.array((f * w * 0.75, 0, 1.25)), c, 6, 6, **shiny)
        tube(b, [(f * 0.6, -1.1, 2.2), (f * 0.75, -1.35, 3.2)], 0.15, c, 5)
        b.ball((f * 0.78, -1.4, 3.45), 0.46, WHITE, 7, **shiny)
        b.ball((f * 0.75, -1.76, 3.48), 0.24, (0.01, 0.01, 0.01), 5, rough=0.1)
    tube(b, [(-0.7, -1.45, 1.55), (0, -1.68, 1.3), (0.7, -1.45, 1.55)], 0.10, dark, 4)
    return b


def bottle():
    """A letter in a bottle, half in the sand"""
    b, t, green = B(11), B(1), (0.10, 0.42, 0.24)
    t.lathe((0, 0, 0), [(0.01, 0.1), (1.45, 0), (1.6, 0.4), (1.6, 4.4), (1.35, 5.2), (0.62, 6.1), (0.55, 7.6), (0.78, 7.65), (0.78, 8.1), (0.5, 8.1)], green, 14, rough=0.06, coat=1.0, shade=1.0)
    t.lathe((0, 0, 1.0), [(1.62, 0), (1.62, 2.9)], (0.80, 0.66, 0.42), 14, rough=0.25, coat=0.8, shade=1.0)
    t.lathe((0, 0, 2.2), [(1.65, 0), (1.65, 0.35)], RED, 14, rough=0.25, coat=0.8, shade=1.0)
    t.lathe((0, 0, 8.0), [(0.5, 0), (0.62, 1.0), (0.01, 1.05)], (0.45, 0.28, 0.14), 9, pattern=3)
    put(b, t, (-3.2, 0, 1.0), 1.0, 0.25, side=1.18)
    b.ball((-3.4, 0.4, 0), 2.7, SAND, 14, squash=0.42, bumps=0.10, **land)
    P.tuft(b, (-4.4, 1.6, 0.5), b.rng, 4.0, 10)
    return b


def small_castle():
    b = B(12)
    b.lathe((0, 0, 0), [(5.2, 0), (4.4, 0.8), (0.01, 0.9)], WET, 18, **land)
    for x, y, r, z in ((-2.6, -1.2, 1.25, 2.4), (2.6, -1.2, 1.25, 2.4), (0, 1.1, 1.7, 4.2)):
        b.lathe((x, y, 0.7), [(r * 1.1, 0), (r, z), (r * 1.2, z + 0.2), (r * 1.2, z + 0.7), (0.01, z + 0.7)], np.array(WET) * 1.08, 12, **land)
        for i in range(6):
            a = i * math.pi / 3
            b.box((x + r * 0.95 * math.cos(a), y + r * 0.95 * math.sin(a), 1.4 + z), (0.5, 0.55, 0.55), np.array(WET) * 1.12, a, **land)
    b.box((0, -1.3, 0.8), (4.0, 0.9, 2.1), WET, **land)
    b.box((0, -1.8, 0.8), (1.1, 0.15, 1.5), np.array(SAND) * 0.2)
    b.cone((0, 1.1, 5.6), 1.45, 1.9, np.array(WET) * 1.1, 12, **land)
    b.bar((0, 1.1, 7.2), (0, 1.1, 9.0), 0.08, WOOD, 4)
    b.add([(0, 1.1, 8.95), (1.9, 1.0, 8.4), (0, 1.1, 7.85)], np.tile((0, -1, 0.3), (3, 1)), [(0, 1, 2)], RED, shade=1.0)
    for x in (-3.6, -1.6, 1.7, 3.8):
        b.ball((x, -3.1 - 0.3 * abs(x) % 1 + abs(x) * 0.35, 0.75), 0.38, (0.86, 0.72, 0.58), 6)
    return b


def cool_box():
    """A cool box full of ice and bottles, its lid open"""
    b, h = B(13), None
    h = H(b, 0, 0, 0, 0.2)
    h.box(0, 0, 0.3, (4.6, 7.4, 3.8), (0.78, 0.10, 0.04), rough=0.35, coat=0.6)
    h.box(0, 0, 3.7, (4.9, 7.7, 0.6), WHITE, rough=0.4)
    h.box(2.4, 0, 1.7, (0.2, 2.6, 1.1), WHITE, rough=0.4)
    h.box(0, 0, 4.1, (4.0, 6.8, 0.35), (0.62, 0.78, 0.84), rough=0.1, coat=1.0)
    beam(b, h(-2.4, 0, 4.4), h(-4.0, 0, 7.9), 7.7, 0.7, WHITE, rough=0.4)
    for v in (-2.9, 2.9):
        for u in (-1.8, 1.8):
            h.box(u, v, 0, (0.8, 0.8, 0.4), DARK)
    for v, u, c, s in ((-2.3, 0.4, (0.08, 0.36, 0.10), -0.16), (-0.8, -0.5, (0.50, 0.20, 0.03), 0.10), (0.6, 0.5, (0.08, 0.36, 0.10), 0.06), (2.2, -0.2, (0.82, 0.42, 0.03), 0.22)):
        t = B(1)
        t.lathe((0, 0, 0), [(0.62, 0), (0.62, 1.7), (0.24, 2.5), (0.24, 3.3), (0.01, 3.32)], c, 8, rough=0.08, coat=1.0, shade=1.0)
        t.lathe((0, 0, 3.0), [(0.3, 0), (0.3, 0.35), (0.01, 0.36)], WHITE, 7)
        put(b, t, h(u, v, 3.9), 1.0, 0, side=s)
    for i in range(7):
        b.box(h(b.rng.uniform(-1.6, 1.6), -3 + i, 4.2), (0.8, 0.8, 0.6), (0.72, 0.86, 0.90), i * 1.3, rough=0.08, coat=1.0)
    return b


def towel():
    """A rolled towel, sun glasses and sun cream"""
    b = B(14)
    x, y = -5.18 + 1.15 * np.arange(9), np.array((-2.5, -1.9, -0.6, 0.7, 1.8))
    two = np.where((np.arange(9) % 2 == 0)[None, :, None], SUN, WHITE)
    wave, side = np.sin(x * 1.9 + 0.5), np.sin(y * 2.3) * 0.10             # thin cloth: the front edge swings and lifts a little, the sides are not straight
    F = np.array([[(x[c] + side[r] * (c in (0, 8)), y[r] + (0.13 * wave[c] if r < 2 else 0), 0.15 + (0.09 * (1 + math.sin(x[c] * 1.3)) if r == 0 else 0)) for c in range(9)] for r in range(5)])
    sheet(b, F, two * np.ones((5, 1, 1)), up=True, sharp=True, rough=0.95, shade=0.9)
    for E, c in ((F[0], two[0] * 0.75), (F[:, 0], two[0, :1] * 0.7), (F[:, 8], two[0, 7:8] * 0.7)):
        sheet(b, np.stack([E, E - (0, 0, 0.13)]), np.broadcast_to(c, (2, len(E), 3)), away=np.array((-0.6, 1.0, 0.1)), sharp=True, rough=0.95)
    a, r, m = np.radians(np.linspace(-90, 250, 18)), 1.35, np.array((1.8, 1.5))
    sheet(b, np.array([[(q, m[0] + r * math.cos(e), m[1] + r * math.sin(e)) for q in x] for e in a]), two * np.ones((18, 1, 1)), away=np.array([(q, *m) for _ in a for q in x]), sharp=True, rough=0.95)
    t = np.linspace(0, 1, 33)
    g = math.radians(250) - t * 4 * math.pi
    for f in (-1, 1):
        e = x[0 if f < 0 else 8]
        b.add([(e, *m)] + [(e, m[0] + r * math.cos(q), m[1] + r * math.sin(q)) for q in (*a, a[0])], np.tile((f, 0, 0), (20, 1)), [(0, i, i + 1) for i in range(1, 19)], (SUN if f < 0 else WHITE), rough=0.95)
        S = [[(e + f * 0.03, m[0] + (r * (1 - 0.88 * k) - w) * math.cos(q), m[1] + (r * (1 - 0.88 * k) - w) * math.sin(q)) for w in (0.0, 0.10)] for k, q in zip(t, g)]
        sheet(b, S, (0.50, 0.25, 0.02), away=np.array((-0.6, *m)), rough=0.95)                    # the layers of the roll
        b.lathe((-1.5 + f * 1.0, -0.9, 0.20), [(0.92, 0), (0.92, 0.9)], (0.02, 0.02, 0.02), 12, squash=0.25, rough=0.2)
        P.egg(b, (-1.5 + f * 1.0, -1.15, 0.79), np.array((0.85, 0, 0)), np.array((0, 0.13, 0)), np.array((0, 0, 0.62)), (0.03, 0.03, 0.035), 6, 9, rough=0.04, coat=1.0)
        b.bar((-1.5 + f * 1.85, -1.0, 1.04), (-1.5 + f * 1.8, 0.7, 0.28), 0.12, (0.02, 0.02, 0.02), 4)
    b.bar((-1.7, -1.1, 0.94), (-1.3, -1.1, 0.94), 0.12, (0.02, 0.02, 0.02), 4)
    b.lathe((2.4, -0.9, 0.14), [(0.9, 0), (0.95, 2.9), (0.75, 3.4)], (0.88, 0.40, 0.03), 12, squash=0.6, **shiny)
    b.lathe((2.4, -0.9, 1.04), [(0.96, 0), (0.97, 1.0)], WHITE, 12, squash=0.62)
    b.cylinder((2.4, -0.9, 3.44), 0.5, 0.9, WHITE, 9)
    return b


def toy_boat():
    """A little wooden sailing boat"""
    b = B(15)
    t = Builder(80, SKY, GROUND, 2)
    x, q = np.linspace(-1, 1, 11), np.linspace(-1, 1, 7)
    half = 1.5 * np.where(x < 0, 1 - 0.3 * x * x, np.maximum(1 - np.abs(x) ** 2.4, 0) ** 0.8) + 0.02
    X, S = np.meshgrid(x * 4.6, q, indexing="ij")
    top = 2.0 + 0.7 * np.maximum(x, 0) ** 2
    Y, Z = half[:, None] * np.sign(S) * np.abs(S) ** 0.55, top[:, None] - top[:, None] * (1 - np.abs(S) ** 2.6)
    sheet(t, np.stack([X, Y, Z], 2), np.where((np.abs(S) > 0.8)[..., None], WHITE, RED), away=np.array((0, 0, 1.4)), sharp=True, **shiny)
    sheet(t, np.stack([np.stack([x * 4.5, -half * 0.96, top - 0.15], 1), np.stack([x * 4.5, half * 0.96, top - 0.15], 1)], 1), (0.52, 0.32, 0.15), up=True, pattern=3, shade=1.0)
    t.box((-1.6, 0, 1.8), (2.2, 1.5, 1.1), SUN)
    t.bar((0.4, 0, 1.6), (0.4, 0, 8.6), 0.15, WOOD, 6)
    for A, c in (([(0.15, 0, 8.2), (0.15, -0.35, 5.4), (0.15, 0, 2.8), (-3.6, 0, 2.9)], WHITE), ([(0.7, 0, 7.4), (0.7, -0.3, 5.2), (0.7, 0, 3.0), (3.7, 0, 3.0)], BLUE)):
        for s in (-1, 1):
            t.add(A, np.tile((0, s, 0.2), (4, 1)), [(0, 1, 3), (1, 2, 3)], c, shade=1.0, rough=0.8)
    put(b, t, (0, 0, 0.0), 1.0, 0.2, back=0.12)
    b.ball((0.3, 0.5, 0), 3.4, SAND, 14, squash=0.22, bumps=0.1, **land)
    return b


def pineapple():
    b = B(16)
    n, m, t, a = 9, 12, np.linspace(-1, 1, 9), np.linspace(0, 2 * math.pi, 13)
    for i in range(n - 1):
        for j in range(m):
            e = (j + 0.5 * (i % 2)) * 2 * math.pi / m
            z = 2.6 + 2.45 * (i - 3.5) / 4
            r = 1.95 * math.sqrt(max(1 - ((i - 3.5) / 4.6) ** 2, 0.1))
            d, s = np.array((math.cos(e), math.sin(e), 0)), np.array((-math.sin(e), math.cos(e), 0))
            c, w = np.array((0, 0, z)) + d * r, 0.60 * r / 1.95
            D = [c - s * w, c - (0, 0, 0.62), c + s * w, c + (0, 0, 0.62)]
            tip, col = c + d * 0.32, np.array((0.84, 0.44, 0.04)) * b.rng.uniform(0.8, 1.15)
            for k in range(4):
                A, E = D[k], D[(k + 1) % 4]
                b.add([A, E, tip], np.tile(d + (c * 0 + ((A + E) / 2 - c)) * 0.8, (3, 1)), [(0, 1, 2)], [col * 0.45, col * 0.45, col], rough=0.5)
    b.ball((0, 0, 2.6), 1.95, (0.34, 0.16, 0.02), 10, squash=1.3)
    for i in range(18):
        e, k = i * 2.4, i / 18
        d, s = np.array((math.cos(e), math.sin(e), 0)), np.array((-math.sin(e), math.cos(e), 0))
        out, high = 2.3 * (1 - k) + 0.3, 1.6 + 2.4 * k
        q = [np.array((0, 0, 4.9)) + d * 0.35, np.array((0, 0, 4.9 + high * 0.75)) + d * out * 0.55, np.array((0, 0, 4.9 + high)) + d * out]
        b.add([q[0] - s * 0.35, q[0] + s * 0.35, q[1] + s * 0.25, q[1] - s * 0.25, q[2]], np.tile(d + (0, 0, 0.7), (5, 1)), [(0, 1, 2), (0, 2, 3), (3, 2, 4)], np.array((0.10, 0.30, 0.06)) * b.rng.uniform(0.8, 1.4), rough=0.6, shade=1.0)
    t = B(1)
    t.lathe((0, 0, 0), [(0.01, 0), (1.7, 0), (1.7, 0.55), (0.55, 0.55), (0.55, 0.3)], (0.90, 0.62, 0.10), 14, rough=0.4)
    t.lathe((0, 0, 0), [(1.72, 0.02), (1.72, 0.5)], (0.45, 0.24, 0.04), 14)
    put(b, t, (2.7, -0.9, 0.0), 1.0, 0.3, back=0.05)
    return b


def gull():
    """A gull on a stone, a small one beside it"""
    b = B(17)
    P.crag(b, (-0.8, 0.4, 0), 2.7, b.rng, (0.34, 0.27, 0.20), 0.75)
    P.gull(b, (-0.8, 0.3, 1.7), -0.9, 0.95)
    b.ball((3.2, -0.7, 0.2), 0.9, (0.50, 0.44, 0.38), 8, squash=0.6)
    P.tuft(b, (-3.0, 1.4, 0), b.rng, 3.6, 10)
    P.tuft(b, (1.6, 1.7, 0), b.rng, 2.8, 8)
    return b


def mask():
    """Diving mask, snorkel and one flipper stuck in the sand"""
    b = B(18)
    a = np.linspace(0, 2 * math.pi, 21)
    x, z = 2.5 * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.7, 1.7 + 1.45 * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.7
    tube(b, np.stack([-1.4 + x, -1.2 + 0.05 * x * x, z], 1), 0.36, (0.90, 0.46, 0.02), 7, **shiny)
    sheet(b, np.stack([np.stack([-1.4 + x * k, -1.3 + 0.05 * (x * k) ** 2, 1.7 + (z - 1.7) * k], 1) for k in (0.001, 0.6, 1)]), (0.05, 0.30, 0.38), away=np.array((-1.4, 9, 1.7)), rough=0.04, coat=1.0)
    sheet(b, np.stack([np.stack([-1.4 + x * k, 0.6 * (k < 1) - 1.1 + 0.05 * x * x, 1.7 + (z - 1.7) * k], 1) for k in (1.0, 0.8)]), (0.03, 0.03, 0.04), away=np.array((-1.4, -1, 1.7)))
    tube(b, [(1.5, -1.0, 0.8), (1.9, -0.9, 0.5), (2.4, -0.6, 1.4), (2.3, 0.2, 5.0), (1.9, 0.6, 7.6)], 0.30, (0.03, 0.18, 0.55), 7, **shiny)
    tube(b, [(1.97, 0.55, 6.9), (1.88, 0.6, 7.7)], 0.36, (0.90, 0.46, 0.02), 7, **shiny)
    q = np.linspace(-1, 1, 7)
    for f, c in ((1, 1.0), (-1, 0.6)):
        S = np.array([[(-2.2 + u * w - 0.06 * h_ * h_, 1.5 + 0.10 * h_ - 0.12 * (i % 2) - 0.1 * f, h_) for i, u in enumerate(q)] for h_, w in ((-0.3, 0.9), (2.0, 1.15), (4.5, 1.7), (6.8, 2.0), (7.3, 1.7))])
        sheet(b, S, np.array((0.03, 0.40, 0.42)) * c, away=np.array((-2.2, 1.5 + 30 * f, 3.0)), **shiny)
    b.ball((-2.2, 1.6, 0), 1.8, SAND, 10, squash=0.35, **land)
    b.ball((0.4, -0.6, 0), 3.0, SAND, 10, squash=0.10, **land)
    return b


def melon():
    """A water melon, cut open"""
    b, rind, red = B(19), np.array((0.05, 0.22, 0.04)), (0.80, 0.07, 0.04)
    t = np.linspace(0, 2 * math.pi, 19)
    lat = np.linspace(-math.pi / 2, math.pi / 2, 8)
    S = np.stack([np.outer(np.cos(lat), np.cos(t)) * 2.5, np.outer(np.cos(lat), np.sin(t)) * 2.5, 2.4 + np.repeat(np.sin(lat)[:, None], 19, 1) * 2.4], 2) + (-2.0, 1.0, 0)
    sheet(b, S, np.where((np.arange(19) % 3 == 0)[None, :, None], (0.22, 0.42, 0.10), rind) * np.ones((8, 1, 1)), away=np.array((-2.0, 1.0, 2.4)), rough=0.3, coat=0.5)
    for x, y, turn, back, size in ((2.0, -0.2, 0.15, 0.18, 3.1), (-1.0, -2.6, -0.25, 1.15, 2.7)):
        q, a = B(1), np.linspace(-1, 1, 13) * 1.25
        rim = np.stack([np.sin(a), 0 * a, 1 - np.cos(a)], 1) * size
        c = np.array((0, 0, size * 1.05))
        flip = lambda W: W * (1, 1, 1)
        for y0, f in ((-0.55, -1), (0.55, 1)):
            lay = [(np.stack([c + (rim[i] - c) * k + (0, y0, 0) for i in range(13)])) for k in (0.01, 0.86, 0.94, 1.0)]
            sheet(q, np.stack(lay), np.array([red, red, (0.80, 0.84, 0.58), rind])[:, None] * np.ones((1, 13, 1)), away=np.array((0, -9.0 * f, 1)), rough=0.35, coat=0.4, shade=1.0)
            for i in range(4):
                p = c + (rim[3 + 2 * i] - c) * 0.62
                q.ball((p[0], y0, p[2]), 0.17, (0.02, 0.015, 0.01), 4)
        sheet(q, np.stack([rim + (0, -0.55, 0), rim + (0, 0.55, 0)]), rind, away=c)
        sheet(q, np.stack([np.stack([rim[0], c, rim[-1]]) + (0, s, 0) for s in (-0.55, 0.55)]), red, up=True, shade=1.0)
        put(b, q, (x, y, 0.05), 1.0, turn, back=back)
    return b


def turtle():
    """A small sea turtle on its way to the water"""
    b, green = B(20), np.array((0.20, 0.30, 0.10))
    lat, a = np.linspace(0, math.pi / 2, 6), np.linspace(0, 2 * math.pi, 19)
    S = np.stack([np.outer(np.cos(lat), np.cos(a)) * 2.7, np.outer(np.cos(lat), np.sin(a)) * 3.3 + 0.6, 0.9 + np.repeat(np.sin(lat)[:, None], 19, 1) * 1.9], 2)
    tone = np.where(((np.arange(19) // 1 + np.arange(6)[:, None]) % 3 == 0)[..., None], (0.42, 0.34, 0.12), (0.14, 0.17, 0.05))
    sheet(b, S, tone, away=np.array((0, 0.6, 0)), sharp=True, rough=0.35, coat=0.5, shade=1.0)
    b.lathe((0, 0.6, 0.35), [(2.2, 0), (2.95, 0.4), (2.7, 0.65)], (0.62, 0.50, 0.24), 14, squash=1.2)
    P.egg(b, (0, -3.5, 1.75), np.array((0.85, 0, 0)), np.array((0, 0.2, 0.8)), np.array((0, -1.25, 0.25)), green * 1.3, 7, 8, rough=0.5, shade=1.0)
    for f in (-1, 1):
        b.ball((f * 0.72, -4.0, 2.1), 0.27, (0.01, 0.01, 0.01), 6, rough=0.05, coat=1.0)
        P.egg(b, (f * 3.3, -1.9, 0.65), np.array((0.3, -0.75, 0)), np.array((0, 0, 0.25)), np.array((f * 1.9, 0.9, -0.35)), green * 1.2, 6, 6)
        P.egg(b, (f * 2.0, 3.6, 0.45), np.array((0.6, 0, 0)), np.array((0, 0, 0.25)), np.array((f * 0.7, 1.1, -0.15)), green * 1.2, 6, 6)
    for i in range(3):
        b.ball((-3.4 + i * 3.2, 5.0, 0.05), 0.5, SAND, 5, squash=0.4, **land)
    return b


def hat():
    """A straw hat on a pair of books"""
    b = B(21)
    b.box((0, 0.2, 0), (6.4, 4.4, 1.0), (0.03, 0.20, 0.36), 0.15, rough=0.6)
    b.box((0.1, 0.2, 0.15), (6.5, 4.3, 0.7), CREAM, 0.15)
    b.box((0.2, 0.1, 1.0), (5.6, 4.0, 0.9), (0.66, 0.12, 0.05), -0.2, rough=0.6)
    t = B(1)
    a, q = np.linspace(0, 2 * math.pi, 25), np.array((2.1, 3.2, 4.4, 5.0))[:, None]
    wave = 0.32 * np.sin(3 * a) * (q - 2) / 3
    S = np.stack([q * np.cos(a), q * 0.92 * np.sin(a), 0.3 + wave - 0.05 * (q - 2) ** 2], 2)
    sheet(t, S, (0.72, 0.52, 0.24), up=True, pattern=3, rough=0.95, shade=1.0)
    sheet(t, S - (0, 0, 0.1), (0.36, 0.25, 0.11), away=np.array((0, 0, 90.0)), rough=0.95)
    t.lathe((0, 0, 0.2), [(2.3, 0), (2.15, 1.6), (1.7, 2.3), (0.01, 2.45)], (0.74, 0.54, 0.25), 18, pattern=3, rough=0.95, shade=1.0)
    t.lathe((0, 0, 0.35), [(2.36, 0), (2.27, 0.85)], (0.62, 0.05, 0.03), 18, shade=1.0)
    put(b, t, (0, 0, 2.2), 0.98, 0.3, back=0.16)
    return b


ROW0 = [("bucket and spade", bucket), ("starfish", stars), ("sea snail", snail), ("ball", beach_ball), ("crab", crab), ("fan shells", fan), ("coconut", coconut), ("flip-flops", flip_flops), ("letter in a bottle", bottle), ("small sand castle", small_castle), ("cool box", cool_box), ("towel and glasses", towel), ("toy boat", toy_boat), ("pineapple", pineapple), ("gull on a stone", gull), ("diving mask", mask), ("water melon", melon), ("turtle", turtle), ("straw hat", hat)]
# ---- row 1: little scenes
def hull(t, long, wide, high, one, two, benches=3, inside=(0.46, 0.30, 0.16)):
    """An open boat of wood along x, its bow to the right, its keel on z = 0"""
    x, q = np.linspace(-1, 1, 11), np.linspace(-1, 1, 9)
    half = wide / 2 * np.where(x < 0, 1 - 0.35 * x * x, np.maximum(1 - np.abs(x) ** 2.4, 0) ** 0.8) + 0.03
    X, S = np.meshgrid(x * long / 2, q, indexing="ij")
    top = high * (0.8 + 0.2 * np.abs(x) ** 2)
    Y, Z = half[:, None] * np.sign(S) * np.abs(S) ** 0.55, top[:, None] * np.abs(S) ** 2.4
    sheet(t, np.stack([X, Y, Z], 2), np.where((np.abs(S) > 0.8)[..., None], np.array(two), np.array(one)), away=np.array((0, 0, high * 0.8)), sharp=True, **shiny)
    sheet(t, np.stack([X * 0.96, Y * 0.92, Z + high * 0.05], 2), inside, away=np.array((0, 0, -90.0)), rough=0.7, shade=0.8)
    for f in (-1, 1):
        tube(t, np.stack([x * long / 2, f * half, top + 0.05], 1), 0.05 * high + 0.05, two, 5, **shiny)
    for i in range(benches):
        k = -0.55 + 1.0 * i / max(benches - 1, 1)
        t.box((k * long / 2, 0, high * 0.6), (long * 0.06, wide * 0.86 * (1 - 0.3 * abs(k)), high * 0.07), WOOD, pattern=3)


def shades():
    """Two sunshades with long chairs, somebody sleeps"""
    b = B(30)
    umbrella(b, -5.5, 2.0, 9.2, 17.5, BLUE, WHITE, 0.14, -1.9, 12)
    umbrella(b, 10.5, 5.5, 6.8, 12.5, CORAL, SUN, 0.20, -0.8)
    lounger(b, -10.5, -2.5, -0.12, (0.05, 0.34, 0.66))
    lounger(b, -2.0, -3.0, 0.10, (0.05, 0.34, 0.66))
    lounger(b, 10.0, -1.0, 0.35, SUN)
    person(b, -1.7, -5.4, 0.10, SUN, SUN, 1, 1.75, lying=1.15, arms=((0.3, -0.9, 2.3), (0.3, 0.9, 2.3)))
    b.cylinder((-6.2, -3.0, 0), 0.22, 2.0, WOOD, 6)
    b.cylinder((-6.2, -3.0, 2.0), 1.3, 0.25, WHITE, 10)
    b.lathe((-6.5, -3.1, 2.25), [(0.28, 0), (0.42, 1.1), (0.01, 1.0)], (0.86, 0.36, 0.03), 7, rough=0.1, coat=1.0)
    b.lathe((-5.7, -2.8, 2.25), [(0.28, 0), (0.42, 1.1), (0.01, 1.0)], (0.10, 0.50, 0.36), 7, rough=0.1, coat=1.0)
    h = H(b, 4.2, -6.0, 0, 0.3)
    for i in range(6):
        h.box(0, (i - 2.5) * 0.95, 0.05, (6.4, 0.95, 0.22), (RED, WHITE)[i % 2], rough=0.95)
    ball(b, (14.5, -5.5, 1.5), 1.5)
    return b


def guard():
    """The high chair of the life guard"""
    b, h = B(31), None
    h = H(b)
    for u in (-1, 1):
        for v in (-1, 1):
            h.bar((u * 3.6, v * 4.2, 0), (u * 2.0, v * 2.6, 12.5), 0.42, WHITE, 6)
        for z in (4.0, 8.0):
            k = 1 - z / 12.5
            h.bar((u * (2.0 + 1.6 * k), -(2.6 + 1.6 * k), z), (u * (2.0 + 1.6 * k), 2.6 + 1.6 * k, z), 0.28, WHITE, 5)
    for v in (-1, 1):
        h.bar((-3.5, v * 4.1, 0.6), (2.1, v * 2.7, 11.8), 0.28, WHITE, 5)
        h.bar((3.0, v * 2.3, 14.2), (-2.4, v * 2.6, 14.2), 0.34, WHITE, 5)
        h.bar((2.6, v * 2.3, 12.4), (2.6, v * 2.3, 14.2), 0.28, WHITE, 5)
    h.box(0, 0, 12.2, (6.0, 6.0, 0.6), (0.72, 0.09, 0.04), **planks)
    beam(b, h(-2.2, 0, 12.6), h(-3.0, 0, 17.0), 5.6, 0.5, (0.72, 0.09, 0.04))
    for i in range(4):
        h.bar((3.9 - 0.42 * i, -1.7, 1.6 + 2.7 * i), (3.9 - 0.42 * i, 1.7, 1.6 + 2.7 * i), 0.24, WOOD, 5)
    person(b, 0, -0.5, 0, RED, RED, 0, 12.8, sit="chair", hat=WHITE, arms=((1.6, -0.5, 3.9), (1.0, 1.0, 2.5)))
    umbrella(b, 0, 2.6, 5.6, 9.6, RED, SUN, 0.12, -1.57, 10, 12.4)
    ring(b, h(2.75, 3.1, 8.3), 1.55, 0.42, RED, WHITE, (0.6, -1, 0.15), 16, 6, **shiny)
    t = B(1)
    board(t, (0, 0, 0), 0, 9.5, SUN, RED, 0.0)
    put(b, t, (-5.6, -0.9, 0), 1.0, -0.25, back=0.18)
    flag(b, (5.6, 1.0, 0), 13, 4.6, 2.8, RED, SUN)
    b.ball((0, 0.4, 0), 6.5, SAND, 16, squash=0.09, bumps=0.1, **land)
    tufts(b, ((-7.2, 1.6), (7.0, 2.6)), 3.6)
    return b


def volley():
    """Two against two at the net"""
    b = B(32)
    for v in (-15.5, 15.5):
        b.bar((v, 1, 0), (v, 1, 11.5), 0.42, SUN, 7)
        b.bar((v, 1, 11.2), (v * 1.24, 1, 0), 0.07, WHITE, 3)
        b.ball((v, 1, 0), 1.3, SAND, 8, squash=0.4, **land)
    t = B(1)
    for z in (6.7, 11.0):
        b.box((0, 1, z), (31, 0.15, 0.5), WHITE)
    for i in range(1, 22):
        b.bar((-15.5 + i * 31 / 22, 1, 6.7), (-15.5 + i * 31 / 22, 1, 11.2), 0.06, (0.07, 0.07, 0.09), 3)
    for z in (7.9, 8.9, 9.9):
        b.bar((-15.5, 1, z), (15.5, 1, z), 0.06, (0.07, 0.07, 0.09), 3)
    person(b, -8.5, -5.0, 2.6, CORAL, NAVY, 0, 0, arms=((0.9, -0.55, 6.0), (0.9, 0.55, 6.0)), size=1.12)
    c, s = math.cos(2.6), math.sin(2.6)
    ball(b, (-8.5 + 1.1 * s, -5.0 - 1.1 * c, 7.7), 0.95, (WHITE, SUN, WHITE, BLUE, WHITE, SUN))
    person(b, 5.8, -6.0, -0.5, WHITE, TEAL, 1, 0, arms=((1.6, -0.5, 3.2), (1.6, 0.4, 3.2)), legs=((0.9, -0.9, 0), (-0.7, 0.9, 0)), size=1.12)
    person(b, 2.0, 6.0, 0.2, BLUE, SUN, 2, 0, arms=((0.6, -1.2, 5.8), (0.6, 1.2, 5.8)), legs=((0.6, -0.9, 0), (-0.4, 0.9, 0)), size=1.12)
    person(b, 11.5, 5.0, 0.1, SUN, RED, 3, 0, arms=((1.4, -0.9, 3.4), (1.4, 0.9, 3.4)), size=1.12)
    for x0, y0, x1, y1 in ((-18, -9.5, 18, -9.5), (-18, 9, 18, 9), (-18, -9.5, -18, 9), (18, -9.5, 18, 9)):
        b.bar((x0, y0, 0.08), (x1, y1, 0.08), 0.13, BLUE, 4)
    return b


def boats():
    """Two boats pulled up on the sand, with nets and oars"""
    b, t = B(33), Builder(60, SKY, GROUND, 1)
    hull(t, 24, 7.6, 4.6, (0.03, 0.34, 0.50), WHITE, 3)
    t.box((-3.5, 0, 3.0), (5.2, 4.4, 5.4), CREAM, **planks)
    t.box((-3.2, 0, 8.4), (6.6, 5.4, 0.5), RED)
    for f in (-1, 1):
        t.box((-3.3, f * 2.25, 5.3), (3.6, 0.15, 2.0), DARK, **glass)
    t.box((-0.85, 0, 5.3), (0.15, 3.4, 2.0), DARK, **glass)
    t.bar((3.0, 0, 1.5), (3.0, 0, 16.5), 0.26, WOOD, 6)
    t.bar((3.0, 0, 15.8), (11.6, 0, 4.8), 0.05, (0.2, 0.2, 0.2), 3)
    t.bar((3.0, 0, 15.8), (-11.4, 0, 4.8), 0.05, (0.2, 0.2, 0.2), 3)
    for i in range(6):
        q = np.array((3.0, 0, 15.8)) * (1 - (i + 0.6) / 7) + np.array((11.6, 0, 4.8)) * (i + 0.6) / 7
        t.add([q + (-0.6, 0, 0.7), q + (0.6, 0, -0.7), q + (-0.2, 0, -1.6)], np.tile((0, -1, 0.2), (3, 1)), [(0, 1, 2)], (RED, SUN, WHITE)[i % 3], shade=1.0)
    put(b, t, (-3.0, 3.8, 0.35), 1.0, -0.22, back=0.16)
    t = Builder(60, SKY, GROUND, 1)
    hull(t, 13, 5.0, 3.0, (0.76, 0.28, 0.05), CREAM, 2)
    for f in (-1, 1):
        t.bar((-5.5, f * 1.4, 2.2), (6.5, f * 1.1, 3.4), 0.18, WOOD, 5)
        t.box((-6.4, f * 1.45, 2.0), (2.4, 0.9, 0.2), WHITE)
    put(b, t, (8.5, -6.0, 0.1), 1.0, 0.5, back=-0.14)
    for x, y, turn in ((-9.0, 2.0, 0.3), (2.4, 1.2, 0.3)):
        b.box((x, y, 0), (1.2, 7.0, 0.8), WOOD, turn, pattern=3)
    b.ball((-11.5, -5.0, 0), 2.6, (0.10, 0.26, 0.24), 12, squash=0.55, bumps=0.2, pattern=3, rough=1.0)
    for x, y, c in ((-13.6, -6.6, RED), (-10.2, -7.2, WHITE), (-8.4, -5.8, RED)):
        b.ball((x, y, 0.75), 0.75, c, 8, **shiny)
    crate(b, -4.6, -6.6, 0.2, (3.6, 2.6, 1.9), (0.50, 0.55, 0.58), n=5)
    return b


def jeep():
    """An open car with surfboards on its roof"""
    b, t, body = B(34), Builder(60, SKY, GROUND, 1), (0.05, 0.40, 0.36)
    t.box((-0.6, 0, 2.0), (16.4, 7.0, 2.6), body, **shiny)
    t.box((-3.8, 0, 4.6), (9.6, 7.0, 1.7), CREAM, **shiny)
    t.box((4.5, 0, 4.6), (6.0, 5.4, 1.3), body, taper=0.94, **shiny)
    t.box((-3.4, 0, 5.4), (7.8, 5.8, 1.0), (0.16, 0.10, 0.06))
    for x in (-5.6, -1.0):
        t.box((x, 0, 5.0), (1.7, 5.4, 1.4), (0.60, 0.36, 0.16))
        beam(t, (x - 1.0, 0, 6.0), (x - 1.5, 0, 9.0), 5.0, 0.7, (0.60, 0.36, 0.16))
    t.quad([(1.3, -3.0, 6.2), (1.3, 3.0, 6.2), (0.3, 2.8, 9.4), (0.3, -2.8, 9.4)], (0.30, 0.42, 0.45), **glass)
    for y in (-3.1, 3.1):
        t.bar((1.4, y, 6.0), (0.3, y * 0.94, 9.7), 0.22, CREAM, 5)
        t.bar((-7.9, y, 6.0), (-7.6, y * 0.94, 9.7), 0.24, CREAM, 5)
        t.bar((0.3, y * 0.94, 9.7), (-7.6, y * 0.94, 9.7), 0.24, CREAM, 5)
        for x in (4.9, -5.5):
            t.box((x, y * 1.13, 3.1), (4.6, 1.5, 0.5), DARK)
            t.bar((x, y * 0.7, 1.85), (x, y * 1.33, 1.85), 1.85, (0.025, 0.025, 0.025), 14, rough=0.9)
            t.cylinder((0, 0, 0), 0.01, 0.01, DARK, 3)
            for r_, c in ((1.85, (0.03, 0.03, 0.03)), (1.1, CREAM), (0.4, (0.4, 0.4, 0.4))):
                a = np.linspace(0, 2 * math.pi, 13)
                w = y * 1.33 + math.copysign(0.02 * (3 - r_), y)
                sheet(t, np.stack([np.stack([x + k * r_ * np.cos(a), 0 * a + w, 1.85 + k * r_ * np.sin(a)], 1) for k in (0.01, 1)]), c, away=np.array((x, 0, 1.85)), rough=0.6, shade=0.9)
    for x in (0.3, -3.8, -7.6):
        t.bar((x, -3.2, 9.8), (x, 3.2, 9.8), 0.24, CREAM, 5)
    t.box((7.7, 0, 2.2), (0.7, 7.4, 1.1), (0.55, 0.55, 0.54), rough=0.3, metal=1.0)
    for y in (-2.0, 2.0):
        t.bar((7.4, y, 4.5), (7.8, y, 4.5), 0.75, (0.90, 0.86, 0.70), 9, **glass)
        t.box((7.6, y, 4.45), (0.4, 0.9, 0.9), (0.95, 0.92, 0.78), **shiny)
    for i in range(5):
        t.box((7.55, -0.9 + 0.45 * i, 3.6), (0.3, 0.2, 1.6), DARK)
    for y, c, e, z in ((-1.5, WHITE, RED, 10.5), (1.6, SUN, BLUE, 10.5)):
        s = Builder(60, SKY, GROUND, 1)
        board(s, (0, 0, 0), math.pi / 2, 17, c, e, 0.0)
        q = Builder(60, SKY, GROUND, 1)
        put(q, s, (0, 0, 0), 1.0, math.pi / 2, 0)
        put(t, s, (-12.0, y, z), 1.0, 0.0, side=math.pi / 2)
    put(b, t, (0, 0, 0), 1.0, math.pi + 0.42)
    person(b, 3.0, -8.0, 0.4, WHITE, CORAL, 1, hat=STRAW, size=1.1)
    b.ball((-8, -7.2, 0), 1.4, SAND, 8, squash=0.3, **land)
    return b


def fruit():
    """A stall with fruit"""
    b = B(35)
    h = H(b)
    P.deck(b, (-12.5, -1.2, 0.5), (12.5, -1.2, 0.5), 15, DECK, 0.5)
    for x in (-10.5, 10.5):
        b.bar((x, 5.5, 0.4), (x, 5.5, 15.5), 0.42, WOOD, 6)
        b.bar((x, -4.2, 0.4), (x, -4.2, 13.0), 0.42, WOOD, 6)
    b.box((0, 6.0, 0.4), (21, 0.5, 9.5), (0.05, 0.40, 0.42), **planks)
    awning(b, 0, 5.8, 15.6, 24, 11.6, RED, WHITE, 2.9, 10)
    cloth(b, [[(-12, 5.8, 15.6), (12, 5.8, 15.6)], [(-12, 8.4, 13.6), (12, 8.4, 13.6)]], RED)
    b.box((0, -1.0, 0.4), (20, 3.6, 3.4), DECK, **planks)
    for i, c in enumerate(((0.86, 0.36, 0.02), (0.66, 0.06, 0.03), (0.86, 0.66, 0.05), (0.16, 0.40, 0.05))):
        x = -7.5 + 5.0 * i
        beam(b, (x, -4.2, 3.1), (x, -0.6, 5.0), 4.6, 0.4, WOOD)
        for k in range(8):
            b.ball((x - 1.45 + 1.45 * (k % 3), -3.6 + 1.25 * (k // 3), 4.0 + 0.66 * (k // 3)), 0.70, np.array(c) * b.rng.uniform(0.8, 1.15), 5, rough=0.4)
    for i in range(3):
        P.egg(b, (-6 + 6 * i, -1.6, 10.6), np.array((0.9, 0, 0)), np.array((0, 0.9, 0)), np.array((0.1, 0, -1.5)), (0.88, 0.62, 0.05), 6, 6, rough=0.5)
        b.bar((-6 + 6 * i, -1.6, 11.8), (-6 + 6 * i, -1.6, 14.2), 0.07, WOOD, 3)
    person(b, 1.5, 2.6, 0.1, WHITE, TEAL, 2, 1.4, hat=STRAW, size=1.2, arms=((1.6, -0.8, 3.6), (1.6, 0.8, 3.6)))
    person(b, -6.5, -8.6, math.pi - 0.3, CORAL, WHITE, 1, size=1.1)
    b.ball((11.8, -6.4, 1.2), 1.35, (0.05, 0.22, 0.04), 9, squash=0.95, rough=0.35)
    b.ball((9.5, -7.6, 1.1), 1.2, (0.09, 0.28, 0.06), 9, squash=0.95, rough=0.35)
    return b


def picnic():
    """Three friends on a cloth under a small palm"""
    b = B(36)
    n = 8
    for i in range(n):
        for j in range(5):
            x0, y0 = -8 + 2.0 * i, -7 + 2.2 * j
            b.quad([(x0, y0, 0.22), (x0 + 2.0, y0, 0.22), (x0 + 2.0, y0 + 2.2, 0.22), (x0, y0 + 2.2, 0.22)], RED if (i + j) % 2 else WHITE, rough=0.95, shade=1.0)
    b.box((0, -1.5, 0), (16.2, 11.2, 0.2), np.array(RED) * 0.6)
    person(b, -5.6, -0.6, 0.9, SUN, BLUE, 0, 0.2, sit=True, hat=STRAW, size=1.15, arms=((1.4, -0.7, 3.4), (0.8, 1.0, 2.5)))
    person(b, 5.4, 0.8, -0.7, WHITE, RED, 1, 0.2, sit=True, size=1.15, arms=((0.8, -1.0, 2.5), (1.4, 0.5, 3.6)))
    person(b, 0.4, 2.2, 0.1, TEAL, NAVY, 3, 0.2, sit=True, size=1.15, arms=((-0.8, -1.2, 2.1), (-0.8, 1.2, 2.1)))
    b.box((3.6, -4.8, 0.2), (3.8, 2.6, 1.9), (0.52, 0.32, 0.13), 0.3, pattern=3, taper=1.12)
    a = np.linspace(0, math.pi, 8)
    tube(b, np.stack([3.6 + 1.8 * np.cos(a), -4.8 + 0.55 * np.cos(a), 2.1 + 1.9 * np.sin(a)], 1), 0.16, (0.40, 0.24, 0.09), 5)
    tube(b, [(2.6, -4.6, 2.4), (4.6, -4.4, 2.5)], 0.42, (0.80, 0.55, 0.26), 6)
    b.cylinder((-1.4, -3.4, 0.24), 1.5, 0.18, WHITE, 12)
    for i in range(3):
        b.ball((-1.9 + 0.55 * i, -3.4 + 0.4 * (i % 2), 0.9), 0.5, (0.86, 0.36, 0.02) if i % 2 else (0.60, 0.05, 0.03), 6)
    b.lathe((0.9, -4.6, 0.24), [(0.42, 0), (0.42, 1.5), (0.15, 2.1), (0.15, 2.7), (0.01, 2.71)], (0.10, 0.34, 0.12), 7, rough=0.08, coat=1.0)
    palm(b, 8.6, 6.2, 18.5, 9.0, 6, 2.4, 0.26, 11)
    bush(b, 10.6, 5.4, 2.6, LEAF, CORAL, 1)
    bush(b, -10.0, 5.6, 2.2, (0.12, 0.30, 0.06), None, 2)
    ball(b, (-10.0, -4.6, 1.5), 1.5, (WHITE, RED, WHITE, RED, WHITE, RED))
    return b


def big_castle():
    """A castle of sand as high as four men, and its builders"""
    b, h = B(37), None
    def tower(x, y, z, r, high, k=8, roofed=True, f=None):
        b.lathe((x, y, z), [(r * 1.14, 0), (r, high * 0.15), (r * 0.94, high), (r * 1.18, high + 0.5), (r * 1.18, high + 1.1), (0.01, high + 1.1)], np.array(WET) * 1.05, 11, **land)
        for i in range(k):
            a = i * 2 * math.pi / k
            b.box((x + r * 0.98 * math.cos(a), y + r * 0.98 * math.sin(a), z + high + 1.1), (r * 0.32, r * 0.40, 0.75), np.array(WET) * 1.12, a, **land)
        for a in (-0.7, 0.5):
            b.box((x + r * 0.97 * math.sin(a), y - r * 0.97 * math.cos(a), z + high * 0.55), (r * 0.26, 0.3, 1.2), np.array(SAND) * 0.2, a)
        if roofed:
            b.cone((x, y, z + high + 1.1), r * 0.92, r * 1.9, np.array(WET) * 1.12, 8, **land)
        if f:
            t = z + high + 1.1 + r * 1.8
            b.bar((x, y, t - 0.2), (x, y, t + 3.2), 0.1, WOOD, 4)
            b.add([(x, y, t + 3.1), (x + 2.8, y - 0.2, t + 2.3), (x, y, t + 1.5)], np.tile((0, -1, 0.3), (3, 1)), [(0, 1, 2)], f, shade=1.0)
    b.lathe((0, 1.5, 0), [(12.5, 0), (11.6, 0.9), (10.9, 0.3), (10.0, 0.3), (9.2, 2.4), (0.01, 2.6)], WET, 20, squash=0.72, **land)
    for x, y, f in ((-6.6, -2.4, RED), (6.6, -2.4, BLUE)):
        tower(x, y, 2.2, 1.9, 4.6, 5, True, f)
    for x in (-6.4, 6.4):
        tower(x, 5.2, 2.2, 1.7, 5.8, 5, True)
    b.box((0, -2.6, 2.2), (11.4, 1.3, 3.8), WET, **land)
    for i in range(6):
        b.box((-4.6 + 1.85 * i, -2.6, 6.0), (0.9, 1.3, 0.8), np.array(WET) * 1.1, **land)
    b.box((0, -3.3, 2.0), (2.4, 0.2, 3.0), np.array(SAND) * 0.2)
    beam(b, (0, -3.0, 2.2), (0, -7.2, 0.7), 2.2, 0.3, WOOD, pattern=3)
    tower(0, 2.0, 2.4, 3.6, 7.0, 8, False)
    tower(0, 2.0, 9.8, 2.1, 4.0, 7, True, SUN)
    person(b, -13.6, -2.6, 1.0, BLUE, BLUE, 0, sit=True, size=0.95, hat=RED, arms=((1.5, -0.4, 3.0), (1.5, 0.4, 3.0)))
    person(b, 13.0, -1.4, -0.9, SUN, CORAL, 1, size=0.95, arms=((1.4, -0.6, 3.0), (0.6, 0.9, 5.4)))
    b.lathe((-11.6, -6.2, 0), [(0.8, 0), (1.15, 2.0), (0.9, 1.9), (0.01, 1.8)], RED, 10, **shiny)
    b.bar((10.2, -6.4, 0.2), (10.8, -5.9, 3.6), 0.17, BLUE, 5)
    return b


def fire():
    """A place for a fire in the evening, with guitar"""
    b = B(38)
    b.lathe((0, 0, 0), [(3.6, 0), (3.2, 0.25), (0.01, 0.2)], (0.10, 0.085, 0.07), 16, pattern=3)
    for i in range(9):
        a = i * 2 * math.pi / 9
        b.ball((3.3 * math.cos(a), 3.0 * math.sin(a), 0.4), 0.95, np.array((0.36, 0.32, 0.28)) * b.rng.uniform(0.7, 1.3), 4, squash=0.8, bumps=0.2, rough=0.9)
    for i in range(6):
        a = i * math.pi / 3 + 0.3
        b.bar((2.3 * math.cos(a), 2.0 * math.sin(a), 0.2), (-0.4 * math.cos(a), -0.4 * math.sin(a), 4.4), 0.34, (0.20, 0.11, 0.06), 5, pattern=3)
    for i in range(8):
        a, r = i * 2.4, 0.35 + 0.13 * i
        x, y, k = r * math.cos(a), r * math.sin(a), 1 - i * 0.075
        b.lathe((x, y, 0.4), [(0.45 * k, 0), (0.75 * k, 1.1 * k), (0.42 * k, 2.7 * k), (0.02, 5.2 * k)], (2.3, 0.75, 0.08) if i % 2 else (2.8, 1.45, 0.24), 5, pattern=255)
    for x, y, a in ((-9.0, 1.5, 1.2), (9.2, 1.0, -1.15), (0, 7.6, 0.05)):
        d = np.array((math.cos(a), math.sin(a), 0)) * 4.4
        b.bar(np.array((x, y, 1.1)) - d, np.array((x, y, 1.1)) + d, 1.1, (0.34, 0.23, 0.14), 8, pattern=33, id=4)
        for f in (-1, 1):
            b.ball(np.array((x, y, 1.1)) + d * f, 1.05, (0.58, 0.42, 0.24), 5, squash=1.0)
    person(b, -8.6, 0.6, 1.25, CORAL, NAVY, 1, 2.1, sit="chair", size=1.15, arms=((1.4, -0.4, 2.7), (1.3, 1.4, 3.2)))
    person(b, 8.8, -0.2, -1.2, WHITE, TEAL, 0, 2.1, sit="chair", size=1.15, arms=((1.8, -0.3, 3.0), (1.6, 0.3, 2.8)))
    person(b, -1.6, 7.4, 0.1, SUN, BLUE, 3, 2.1, sit="chair", size=1.15)
    person(b, 1.9, 7.5, -0.1, TEAL, RED, 2, 2.1, sit="chair", size=1.15, arms=((0.7, -1.5, 3.8), (0.8, 1.0, 2.4)))
    t = B(1)                                                       # the guitar
    for z, r in ((0.85, 0.95), (2.05, 0.72)):
        t.bar((0, -0.35, z), (0, 0.35, z), r, (0.66, 0.32, 0.08), 10, **shiny)
        t.bar((0, -0.37, z), (0, -0.36, z), r * 0.9, (0.66, 0.32, 0.08), 10)
        sheet(t, [[(k * r * math.cos(a), -0.37, z + k * r * math.sin(a)) for a in np.linspace(0, 6.283, 11)] for k in (0.01, 1)], (0.74, 0.40, 0.12), away=np.array((0, 5, z)), **shiny)
    t.box((0, -0.2, 2.6), (0.32, 0.25, 3.2), (0.12, 0.07, 0.04))
    put(b, t, (-6.7, -0.4, 2.3), 0.9, 1.25, side=1.0)
    b.bar((4.7, -1.0, 0.8), (1.6, -0.3, 4.4), 0.08, WOOD, 4)
    crate(b, 11.0, -6.0, 0.3, (3.2, 2.4, 1.8), None)
    for i in range(3):
        b.bar((9.8 + i * 0.95, -6.5, 2.1), (10.3 + i * 0.95, -5.0, 2.2), 0.45, (0.32, 0.20, 0.11), 6, pattern=3)
    ball(b, (-12.6, -5.0, 1.3), 1.3, (SUN, BLUE, SUN, BLUE, SUN, BLUE))
    return b


def parrot(b, x, y, z, turn, one, two, wing, size=1.0):
    t = Builder(20, SKY, GROUND, 1)
    P.egg(t, (0, 0, 2.0), np.array((0.92, 0, 0)), np.array((0, 0.85, 0)), np.array((0, 0.45, 1.75)), one, 9, 9, rough=0.7, shade=1.0)
    t.ball((0, -0.35, 4.1), 0.92, one, 9, shade=1.0)
    for f in (-1, 1):
        P.egg(t, (f * 0.85, 0.25, 1.9), np.array((0.25, 0, 0)), np.array((0, 0.65, 0)), np.array((f * 0.05, 0.6, -1.75)), wing, 7, 7, rough=0.7, shade=1.0)
        t.ball((f * 0.62, -0.85, 4.35), 0.32, WHITE, 6)
        t.ball((f * 0.72, -1.05, 4.38), 0.15, (0.01, 0.01, 0.01), 5, rough=0.1)
    P.egg(t, (0, -1.15, 3.95), np.array((0.38, 0, 0)), np.array((0, 0.4, 0)), np.array((0, -0.25, -0.62)), (0.03, 0.03, 0.03) if two is SUN else (0.88, 0.74, 0.45), 6, 6, rough=0.3)
    P.egg(t, (0, -0.55, 2.2), np.array((0.62, 0, 0)), np.array((0, 0.42, 0)), np.array((0, 0.2, 1.2)), two, 7, 7, shade=1.0)
    beam(t, (0, 0.8, 0.9), (0, 1.9, -3.4), 0.9, 0.25, wing)
    beam(t, (0.35, 0.8, 0.9), (0.6, 1.8, -2.4), 0.6, 0.2, two)
    put(b, t, (x, y, z), size, turn)


def signpost():
    """Boards like arrows on a post, and two parrots"""
    b = B(39)
    b.bar((0, 0.4, 0), (0.3, 0.4, 19.0), 0.55, OLD, 8, pattern=33, id=4)
    for z, f, turn, c, long in ((14.2, 1, 0.12, SUN, 10.5), (11.2, -1, -0.15, (0.05, 0.42, 0.42), 9.5), (8.4, 1, -0.08, WHITE, 8.5)):
        t = B(1)
        x = np.array((-long * 0.38, long * 0.42, long * 0.62, long * 0.42, -long * 0.38, -long * 0.28)) * f
        zz = np.array((-1.15, -1.15, 0, 1.15, 1.15, 0))
        for y, n in ((-0.25, -1), (0.25, 1)):
            t.add(np.stack([x, 0 * x + y, zz], 1), np.tile((0, n, 0), (6, 1)), [(0, 1, 5), (1, 3, 5), (1, 2, 3), (3, 4, 5)], c, pattern=3, rough=0.7, shade=1.0)
        for i in range(6):
            j = (i + 1) % 6
            t.quad([(x[i], -0.25, zz[i]), (x[j], -0.25, zz[j]), (x[j], 0.25, zz[j]), (x[i], 0.25, zz[i])], np.array(c) * 0.6)
        for k in range(2):                                             # it shows the way: two chevrons
            m = (long * 0.05 + k * long * 0.16) * f
            for s in (-1, 1):
                beam(t, (m, -0.32, s * 0.75), (m + f * 0.7, -0.32, 0), 0.05, 0.35, NAVY)
        put(b, t, (0.2, -0.3, z), 1.0, turn, side=0.04 * f)
    b.bar((-2.9, 0.4, 17.2), (3.2, 0.4, 17.6), 0.32, OLD, 6, pattern=3)
    parrot(b, -1.7, 0.2, 17.4, 0.25, RED, SUN, (0.03, 0.18, 0.52))
    parrot(b, 2.2, 0.2, 17.7, -0.35, (0.03, 0.26, 0.60), (0.88, 0.60, 0.05), (0.03, 0.34, 0.26), 0.92)
    bush(b, 3.4, 1.8, 2.6, LEAF, RED, 2, many=6)
    bush(b, -3.6, 2.2, 1.9, (0.13, 0.32, 0.05), None, 1)
    P.crag(b, (-3.4, -1.6, 0), 1.8, b.rng, (0.40, 0.33, 0.26), 0.7)
    tufts(b, ((-1.2, -1.6), (5.4, -0.6)), 3.2)
    return b


def rack():
    """Surfboards lean on a rail"""
    b = B(40)
    for x in (-13, 0, 13):
        b.bar((x, 2.6, 0), (x, 2.6, 10.5), 0.5, OLD, 6, pattern=3)
    b.bar((-14.5, 2.4, 9.6), (14.5, 2.4, 9.6), 0.42, OLD, 6, pattern=3)
    for i, (c, e, long) in enumerate(((SUN, RED, 17.5), (WHITE, BLUE, 20.5), (TEAL, WHITE, 16.0), (RED, WHITE, 21.5), (WHITE, (0.86, 0.36, 0.05), 18.0), (NAVY, SUN, 15.0))):
        board(b, (-11.6 + 4.7 * i, -0.8, 0), 0.06 * (-1) ** i, long, c, e, 0.22)
    b.ball((0, -0.6, 0), 13.6, SAND, 14, squash=0.045, **land)
    person(b, 15.8, -2.6, -0.5, NAVY, NAVY, 0, size=1.15, arms=((1.2, -0.8, 3.5), (0.3, 1.0, 2.4)))
    tufts(b, ((-15.6, 1.5), (-14.6, 3.2), (16.8, 3.0)), 4.2)
    return b


def cone(b, x, y, z, size, two=(0.86, 0.52, 0.40)):
    """An ice cream"""
    b.lathe((x, y, z), [(0.02, 0), (size * 0.42, size * 1.25), (size * 0.48, size * 1.3)], (0.72, 0.42, 0.14), 10, pattern=33, id=1)
    b.ball((x - size * 0.16, y, z + size * 1.45), size * 0.40, two, 8, shade=1.0)
    b.ball((x + size * 0.20, y, z + size * 1.48), size * 0.36, CREAM, 8, shade=1.0)
    b.ball((x, y, z + size * 1.88), size * 0.34, (0.26, 0.11, 0.05), 8, shade=1.0)


def ice_cart():
    """A man sells ice cream from a cart with a sunshade"""
    b = B(41)
    b.box((0, 0, 2.2), (9.4, 4.4, 4.4), (0.88, 0.84, 0.74), **shiny)
    for i in range(5):
        b.box((-3.75 + 1.88 * i, -2.25, 2.4), (0.95, 0.12, 4.0), (0.04, 0.42, 0.44))
    b.box((0, 0, 6.6), (10.2, 5.2, 0.45), (0.72, 0.09, 0.04), **shiny)
    for x in (-2.7, 0, 2.7):
        b.lathe((x, 0.3, 7.05), [(0.95, 0), (0.95, 0.35), (0.5, 0.65), (0.01, 0.7)], (0.60, 0.60, 0.60), 9, rough=0.25, metal=1.0)
    for x in (-3.2, 3.2):
        ring(b, (x, -2.7, 1.9), 1.65, 0.22, (0.06, 0.05, 0.05), None, (0, 1, 0), 14, 5)
        for a in range(4):
            c, s = math.cos(a * math.pi / 4), math.sin(a * math.pi / 4)
            b.bar((x - 1.6 * c, -2.7, 1.9 - 1.6 * s), (x + 1.6 * c, -2.7, 1.9 + 1.6 * s), 0.09, SUN, 3)
    b.bar((4.6, 0, 6.0), (8.4, 0, 7.0), 0.24, WOOD, 5)
    umbrella(b, 0, 1.2, 8.2, 15.6, SUN, WHITE, 0.10, -1.57, 12, 7.0)
    cone(b, -6.2, -1.6, 5.0, 2.7)
    b.bar((-6.2, -1.4, 0), (-6.2, -1.4, 6.0), 0.22, WOOD, 5)
    person(b, 3.4, 4.2, 0.0, WHITE, RED, 2, size=1.3, hat=WHITE, arms=((1.7, -0.6, 4.4), (0.6, 1.0, 2.6)))
    person(b, -2.2, -7.4, math.pi - 0.2, CORAL, BLUE, 0, size=0.85, arms=((1.2, -0.5, 4.2), (0.4, 0.9, 2.4)))
    person(b, 1.4, -7.8, math.pi + 0.3, TEAL, SUN, 1, size=1.1, hat=STRAW)
    return b


def hammock():
    """Somebody rests between two palms"""
    b = B(42)
    palm(b, -11.4, 1.5, 20.0, 7.6, 7, 3.5, 0.22, 11)
    palm(b, 11.4, 1.0, 17.0, 7.0, 7, -0.3, 0.22, 11)
    q, s = np.linspace(-1, 1, 11), np.linspace(-1, 1, 5)
    W = np.array([[(8.0 * u, 1.2 + v * 1.9 * (1 - 0.75 * u ** 4), 3.0 + 3.3 * u * u + 0.8 * v * v * (1 - u * u)) for v in s] for u in q])
    c = np.where((np.arange(11) % 2 == 0)[:, None, None], (0.78, 0.16, 0.05), (0.88, 0.62, 0.20)) * np.ones((11, 5, 1))
    sheet(b, W, c, up=True, sharp=True, rough=0.95, shade=1.0)
    sheet(b, W - (0, 0, 0.1), c * 0.75, away=np.array((0, 0, 60.0)), sharp=True, rough=0.95, shade=1.0)
    for f in (-1, 1):
        for v in (-0.5, 0.5):
            b.bar((f * 8.0, 1.2 + v, 6.3), (f * 11.2, 1.3, 8.2), 0.09, WHITE, 3)
    t = Builder(20, SKY, GROUND, 1)
    person(t, 0, 0, 0, WHITE, TEAL, 1, lying=1.42, hat=STRAW, size=1.35, arms=((0.6, -0.4, 2.8), (0.6, 0.4, 2.8)))
    put(b, t, (3.6, 0.9, 3.8), 1.0, math.pi / 2 - 0.05)
    bush(b, -13.8, 2.6, 2.6, LEAF, (0.86, 0.60, 0.10), 2)
    bush(b, 13.6, 2.6, 2.0, (0.12, 0.30, 0.05), None, 2)
    crate(b, -5.4, -4.2, 0.2, (3.0, 2.6, 1.9), None)
    b.lathe((-5.4, -4.2, 1.9), [(0.8, 0), (0.95, 0.9), (0.5, 1.5), (0.01, 1.4)], (0.20, 0.115, 0.055), 9, pattern=3)
    b.bar((-5.4, -4.2, 3.0), (-4.7, -4.4, 4.8), 0.1, RED, 4)
    tufts(b, ((-10.4, -1.4), (10.4, -1.6), (12.6, -1.0)), 4.0)
    return b


def tide_pool():
    """Rocks with a pool the sea has left, gulls and starfish"""
    b = B(43)
    patch(b, 0, -1.5, 12.0, 8.0, 0.7, np.array(SAND) * 0.85, 22, 0.08)
    a = np.linspace(0, 2 * math.pi, 25)
    rim = 1 + 0.10 * np.sin(3 * a + 1) + 0.06 * np.sin(5 * a)
    sheet(b, np.stack([np.stack([k * 8.6 * rim * np.cos(a), -2.2 + k * 5.0 * rim * np.sin(a), 0.82 + 0.10 * (k * 5.0 * rim * np.sin(a) + 5) * (k < 1.1)], 1) for k in (0.001, 0.6, 1.0)]), np.array([(0.02, 0.32, 0.38), (0.04, 0.44, 0.46), (0.36, 0.60, 0.54)])[:, None] * np.ones((1, 25, 1)), up=True, shade=1.0, rough=0.05, coat=1.0)
    for x, y, s, k in ((-8.4, 3.4, 5.6, 1.0), (-2.4, 5.2, 4.2, 0.9), (4.6, 4.8, 5.0, 1.35), (10.0, 2.0, 3.4, 0.8), (-11.6, -1.6, 2.6, 0.7), (11.2, -3.8, 2.0, 0.7), (-6.8, -6.8, 1.6, 0.6)):
        P.crag(b, (x, y, 0), s, b.rng, np.array((0.32, 0.25, 0.185)) * b.rng.uniform(0.85, 1.2), k, 11)
    P.gull(b, (4.6, 4.6, 5.6), -1.2, 1.05)
    starfish(b, -7.6, -0.9, 2.3, 1.7, (0.86, 0.26, 0.05), -0.7, 0.3, 20, False)
    starfish(b, 3.2, -6.7, 0.5, 1.4, (0.86, 0.55, 0.10), 0, 0.9, 20, False)
    tufts(b, ((-4.6, 3.6), (7.6, 4.2), (0.6, 5.0)), 5.0, 10)
    bush(b, -10.6, 6.0, 2.4, (0.11, 0.28, 0.06), None, 1)
    return b


def cabins():
    """Three little houses to change in, every one with other stripes"""
    b = B(44)
    for i, (x, y, c, high, turn) in enumerate(((-9.4, 1.0, RED, 10.5, 0.06), (0, 0.2, BLUE, 12.2, 0.0), (9.4, 1.2, (0.88, 0.56, 0.06), 9.6, -0.07))):
        h = H(b, x, y, 0, turn)
        h.box(0, 0, 0, (8.4, 8.2, 0.9), DECK, **planks)
        for k in range(7):
            v = -3.3 + 1.1 * k
            h.box(0, v, 0.9, (7.0, 1.1, high), c if k % 2 == 0 else WHITE, rough=0.7)
        gable(h, 0, 0, high + 0.9, 7.0, 7.7, 4.2 - 0.4 * i, np.array(c) * (0.75 if i else 0.9), WHITE, True, 0.9, 0.45)
        door(h, 3.5, 0, 0.9, np.array(c) * 0.8, WHITE, 3.2, 6.8)
        ring(b, h(3.8, 0, high + 2.3), 0.75, 0.24, np.array(c) * 0.9, None, (math.sin(turn), -math.cos(turn), 0), 12, 5)
        h.box(4.9, 0, 0, (1.6, 4.0, 0.45), DECK)
    b.bar((-13.8, -1.8, 0), (-13.8, -1.8, 8.0), 0.22, WOOD, 5)
    b.bar((-13.8, -1.8, 7.8), (-12.2, 0, 7.4), 0.08, WHITE, 3)
    person(b, 4.6, -6.4, 0.5, TEAL, WHITE, 3, size=1.15, arms=((0.4, -1.0, 2.4), (0.7, 1.2, 5.4)))
    ball(b, (-5.0, -5.8, 1.35), 1.35, (BLUE, WHITE, BLUE, WHITE, BLUE, WHITE))
    bush(b, 14.6, 1.6, 2.2, LEAF, WHITE, 2)
    return b


def treasure():
    """A chest full of gold where two palms cross"""
    b = B(45)
    palm(b, -7.5, 2.8, 20.5, 9.0, 6, 0.0, 0.42, 11)
    palm(b, 7.0, 4.2, 16.5, 8.4, 6, math.pi, 0.46, 11)
    b.ball((0, -0.4, 0), 8.2, SAND, 18, squash=0.20, bumps=0.08, **land)
    t = B(1)
    wood = (0.30, 0.15, 0.06)
    t.box((0, 0, 0), (7.6, 4.6, 3.2), wood, **planks)
    a = np.linspace(0, math.pi, 7)
    lid = np.stack([np.stack([0 * a + x, 2.3 + 2.3 * np.sin(a) * 0.9, 3.4 + 2.3 - 2.3 * np.cos(a)], 1) for x in (-3.8, 3.8)])
    sheet(t, lid, wood, away=np.array((0, 2.0, 5.6)), pattern=3, shade=1.0)
    sheet(t, lid * (0.96, 1, 1) + (0, -0.12, 0), np.array((0.62, 0.10, 0.04)), away=np.array((0, 50, 5.6)), rough=0.9, shade=0.8)
    for x in (-3.8, 3.8):
        t.add(np.vstack([(x, 2.3, 5.7), lid[0] * (0, 1, 1) + (x, 0, 0)]), np.tile((np.sign(x), 0, 0), (8, 1)), [(0, i, i + 1) for i in range(1, 7)], wood)
    for x in (-2.9, 2.9):
        t.box((x, 0, 0), (0.7, 4.8, 3.3), (0.62, 0.42, 0.12), rough=0.3, metal=1.0)
    t.box((0, -2.35, 1.6), (1.4, 0.3, 1.6), (0.62, 0.42, 0.12), rough=0.3, metal=1.0)
    for i in range(16):
        t.cylinder((b.rng.uniform(-3.2, 3.2), b.rng.uniform(-1.8, 1.8), 3.0 + b.rng.uniform(0, 0.9)), 0.62, 0.22, (0.95, 0.62, 0.12), 7, rough=0.22, metal=0.6)
    t.ball((-1.4, -0.4, 3.7), 0.7, RED, 6, rough=0.05, coat=1.0)
    t.ball((1.7, -0.8, 3.8), 0.6, (0.04, 0.40, 0.24), 6, rough=0.05, coat=1.0)
    put(b, t, (0, -1.2, 1.1), 1.0, 0.18, back=0.10)
    for i in range(7):
        b.cylinder((b.rng.uniform(-5.5, 5.5), -4.6 - b.rng.uniform(0, 1.6), 0.45), 0.6, 0.2, (0.95, 0.62, 0.12), 8, rough=0.22, metal=0.6)
    b.bar((6.2, -3.6, 0.2), (7.0, -2.6, 7.2), 0.24, WOOD, 5)
    b.box((6.2, -3.6, 0), (1.8, 0.3, 2.0), (0.25, 0.26, 0.28), 0.5, metal=1.0, rough=0.4)
    bush(b, -10.4, 1.8, 2.6, (0.12, 0.30, 0.05), CORAL, 2)
    for v in b.v:                                                     # nothing of the hill has to reach deep under the sand
        v["pos"][:, 2] = np.maximum(v["pos"][:, 2], round(-0.5 / b.extent * 32767))
    return b


def kayaks():
    """Kayaks on a frame, with paddles"""
    b = B(46)
    for x in (-8.2, 8.2):
        for y in (-3.0, 3.0):
            b.bar((x, y * 1.2, 0), (x, y, 11.6), 0.36, OLD, 6, pattern=3)
        for z in (1.6, 5.4, 9.2):
            b.bar((x, -4.4, z), (x, 3.6, z), 0.30, OLD, 5, pattern=3)
        b.bar((x, -3.0, 11.5), (x, 3.0, 11.5), 0.30, OLD, 5, pattern=3)
    for i, (z, c, e) in enumerate(((3.1, (0.88, 0.42, 0.03), WHITE), (6.9, (0.05, 0.38, 0.56), WHITE), (10.7, RED, SUN))):
        for y in (-1.6,) if i == 2 else (-2.0, 1.8):
            P.egg(b, (0.8 * (-1) ** i, y, z), np.array((0, 1.75, 0)), np.array((0, 0, 1.15)), np.array((12.5, 0, 0.0)), (lambda x, t, c=c, e=e: np.where((np.abs(t) > 0.72)[..., None], np.array(e), np.array(c))) if y < 0 else c, 12, 10, sharp=y < 0, **shiny)
        b.ball((0.8 * (-1) ** i, -1.8, z + 0.95), 1.0, DARK, 8, squash=0.45)
    for x, lean in ((11.6, 0.10), (13.2, -0.05)):
        b.bar((x, -2.0, 0.6), (x + lean * 12, 0.2, 12.6), 0.17, WHITE, 5)
        for z, k in ((1.4, 0.0), (12.0, 1.0)):
            P.egg(b, (x + lean * 12 * k, -2.0 + 2.2 * k, z + 0.4), np.array((0.75, 0, 0)), np.array((0, 0.13, 0)), np.array((lean * 1.4, 0.25, 1.5)), SUN, 6, 7)
    b.bar((10.6, 0.3, 9.0), (14.8, 0.3, 9.0), 0.22, OLD, 5)
    b.bar((14.6, 0.3, 0), (14.6, 0.3, 9.4), 0.26, OLD, 5)
    for i, c in enumerate((CORAL, SUN, TEAL)):
        b.box((-13.4 + 0.2 * i, -1.4 - 0.1 * i, 0.9 * i), (3.6, 3.0, 0.9), c, 0.15 * i, rough=0.9)
    return b


def rings():
    """Swimming rings and an air bed to hire"""
    b = B(47)
    for x in (-9.6, 9.6):
        b.bar((x, 0.6, 0), (x, 0.6, 16.0), 0.5, (0.72, 0.60, 0.42), 7, pattern=33, id=4)
    b.bar((-11.0, 0.6, 15.2), (11.0, 0.6, 15.2), 0.5, (0.72, 0.60, 0.42), 7, pattern=33, id=4)
    for x, z, r, one, two in ((-5.6, 10.0, 2.9, RED, WHITE), (1.0, 9.4, 3.4, SUN, WHITE), (6.6, 10.8, 2.2, (0.05, 0.44, 0.44), WHITE)):
        ring(b, (x, -0.1, z), r, r * 0.33, one, two, (0.08, 1, 0.05), 18, 6, **shiny)
        b.bar((x, 0.3, z + r * 1.2), (x, 0.6, 15.2), 0.10, WHITE, 3)
    ring(b, (-6.0, -3.6, 1.0), 3.0, 1.0, BLUE, WHITE, (0, 0, 1), 18, 6, **shiny)
    t = Builder(30, SKY, GROUND, 1)                                   # a duck to swim with
    ring(t, (0, 0, 1.3), 2.9, 1.25, SUN, None, (0, 0, 1), 16, 7, **shiny)
    tube(t, [(0, -3.2, 1.9), (0, -3.7, 3.6), (0, -3.6, 5.2)], (1.1, 0.95, 0.9), SUN, 8, **shiny)
    t.ball((0, -3.8, 6.0), 1.5, SUN, 10, **shiny)
    P.egg(t, (0, -5.2, 5.8), np.array((0.75, 0, 0)), np.array((0, 0, 0.35)), np.array((0, 0.9, 0.05)), (0.86, 0.28, 0.03), 6, 8, **shiny)
    for f in (-1, 1):
        t.ball((f * 0.72, -4.9, 6.5), 0.32, DARK, 6, **glass)
    put(b, t, (4.6, -3.4, 0), 0.95, 0.75)
    for i in range(5):
        b.bar((-12.6 + 1.25 * i, 2.6, 0.2), (-13.2 + 1.25 * i, 4.0, 10.4), 0.72, (0.05, 0.40, 0.44) if i % 2 else WHITE, 7, **shiny)
    P.flags(b, (-9.6, 0.4, 16.4), (9.6, 0.4, 16.4), 1.6, b.rng, 9)
    b.bar((-9.6, 0.6, 15), (-9.6, 0.6, 17), 0.3, WHITE, 5)
    b.bar((9.6, 0.6, 15), (9.6, 0.6, 17), 0.3, WHITE, 5)
    person(b, 13.0, -1.0, -0.6, CORAL, WHITE, 2, size=1.15, hat=SUN)
    return b


def small_palms():
    """Young palms, rocks and flowers"""
    b = B(48)
    patch(b, 0, 0.5, 11.5, 7.0, 0.5, LAWN, 24, 0.12)
    palm(b, -3.6, 2.0, 19.5, 9.4, 7, 2.6, 0.2, 13)
    palm(b, 3.0, 2.6, 14.5, 8.4, 7, 0.4, 0.3, 11)
    P.crag(b, (4.8, -1.4, 0), 3.4, b.rng, (0.38, 0.30, 0.22), 0.85, 12)
    P.crag(b, (1.4, -2.8, 0), 1.9, b.rng, (0.42, 0.34, 0.25), 0.75, 10)
    bush(b, -7.2, -0.6, 2.8, LEAF, RED, 2, many=7)
    bush(b, 8.4, 1.6, 2.3, (0.13, 0.33, 0.05), SUN, 2, many=6)
    for i in range(12):                                               # an agave
        a = i * 2.4
        d, s, k = np.array((math.cos(a), math.sin(a), 0)), np.array((-math.sin(a), math.cos(a), 0)), 1 - i / 16
        p = np.array((-1.6, -3.6, 0.3))
        q = [p, p + d * 1.9 * k + (0, 0, 2.6 - 1.2 * k), p + d * 3.4 * k + (0, 0, 4.6 - 2.6 * k)]
        b.add([q[0] - s * 0.4, q[0] + s * 0.4, q[1] + s * 0.5, q[1] - s * 0.5, q[2]], np.tile(d * 0.4 + (0, 0, 0.9), (5, 1)), [(0, 1, 2), (0, 2, 3), (3, 2, 4)], np.array((0.16, 0.34, 0.20)) * b.rng.uniform(0.8, 1.3), rough=0.6, shade=0.95)
    tufts(b, ((-9.6, 2.6), (10.4, -0.8), (6.8, -4.0)), 4.6)
    return b


ROW1 = [("shades and chairs", shades), ("life guard", guard), ("boats on the sand", boats), ("fruit stall", fruit), ("volleyball", volley), ("car with boards", jeep), ("big sand castle", big_castle), ("hammock", hammock), ("ice cream cart", ice_cart), ("parrots", signpost), ("changing cabins", cabins), ("picnic", picnic), ("surfboards", rack), ("camp fire", fire), ("treasure", treasure), ("kayaks", kayaks), ("tide pool", tide_pool), ("swimming rings", rings), ("young palms", small_palms)]
# ---- row 2: houses and parks
def house(b, h, u, v, z, deep, wide, high, wall, trim=WHITE):
    """Walls of boards with white corners"""
    h.box(u, v, z, (deep, wide, high), wall, **planks)
    for f in (-1, 1):
        for g in (-1, 1):
            h.box(u + g * (deep / 2 - 0.25), v + f * (wide / 2 - 0.25), z, (0.9, 0.9, high), trim)
    h.box(u, v, z, (deep + 0.5, wide + 0.5, 0.9), np.array(STONE) * 0.9)


def table(b, x, y, z, c=None, shade=None):
    b.bar((x, y, z), (x, y, z + 2.9), 0.25, NAVY, 5)
    b.cylinder((x, y, z + 2.9), 1.9, 0.25, WHITE, 10)
    if shade:
        umbrella(b, x, y, 4.8, 10.4, shade, WHITE, 0.0, 0, 8, z)
    for f in (-1, 1):
        b.box((x + f * 3.0, y, z), (1.5, 1.5, 1.7), WOOD, pattern=3)
        b.box((x + f * 3.7, y, z + 1.7), (0.25, 1.5, 1.9), WOOD, pattern=3)


def beach_bar():
    """The bar under a roof of dry leaves, with a terrace"""
    b = B(60)
    h = H(b)
    P.deck(b, (-37, 2, 1.4), (37, 2, 1.4), 35, DECK, 1.4)
    for i, x in enumerate((-30, -10, 10)):
        b.bar((x, 15, 1), (x, 15, 21), 0.8, WOOD, 7, pattern=33, id=4)
        b.bar((x, -2, 1), (x, -2, 20), 0.8, WOOD, 7, pattern=33, id=4)
    b.box((-10, 15.5, 1.4), (41, 1.2, 18), (0.05, 0.42, 0.40), **planks)
    for z in (9.0, 13.0):
        b.box((-10, 14.2, z), (34, 1.6, 0.4), WOOD)
        for i in range(14):
            b.lathe((-25 + 2.15 * i, 14.2, z + 0.4), [(0.45, 0), (0.45, 1.5), (0.17, 2.5)], ((0.10, 0.34, 0.08), (0.62, 0.26, 0.03), (0.5, 0.05, 0.04), (0.06, 0.24, 0.42))[(i * 7 + int(z)) % 4], 5, rough=0.1, coat=1.0)
    b.box((-10, 1.5, 1.4), (34, 3.4, 5.6), CORAL, **planks)
    for i in range(9):
        b.box((-25.2 + 3.8 * i, -0.3, 1.6), (1.3, 0.25, 5.2), WHITE)
    b.box((-10, 1.0, 7.0), (36.5, 5.0, 0.6), (0.50, 0.30, 0.13), pattern=3, rough=0.3, coat=0.5)
    P.roof(h, -6.5, -10, 19, 25, 49, 11.5, ridge=0.62)
    P.roof(h, -6.5, -10, 28.5, 11, 25, 5.5, np.array(STRAW) * 1.12, 0.6)
    for i, x in enumerate((-22, -16, -10, -4, 2)):
        b.bar((x, -3.4, 1.4), (x, -3.4, 5.2), 0.24, NAVY, 5)
        b.cylinder((x, -3.4, 5.2), 1.2, 0.5, (SUN, RED, BLUE, SUN, RED)[i], 9)
    person(b, -16, -3.2, math.pi, WHITE, BLUE, 0, 5.7, sit="chair", size=1.25, arms=((1.4, -0.6, 3.6), (1.4, 0.6, 3.3)))
    person(b, -4, -3.2, math.pi - 0.3, SUN, CORAL, 1, 5.7, sit="chair", size=1.25, hat=STRAW)
    person(b, -10, 6.2, 0.1, WHITE, NAVY, 2, 1.4, size=1.35, arms=((1.6, -0.5, 4.2), (1.0, 1.0, 4.9)))
    table(b, 20, -4.5, 1.4, shade=SUN)
    table(b, 30.5, 5, 1.4, shade=(0.04, 0.40, 0.44))
    person(b, 23.2, -4.5, -math.pi / 2, TEAL, WHITE, 3, 3.1, sit="chair", size=1.2, arms=((1.4, -0.5, 3.4), (1.2, 0.5, 2.8)))
    for x, c, e in ((-39.5, SUN, BLUE), (-42.5, WHITE, CORAL)):
        board(b, (x, -4, 0), 0.1, 18, c, e, 0.1)
    for a in (17, 36):
        b.bar((a, -14.6, 0), (a, -14.6, 17), 0.32, WOOD, 5)
    b.bar((36, 18, 0), (36, 18, 17), 0.32, WOOD, 5)
    bulbs(b, (14.0, -8, 18.4), (17, -14.6, 17), 0.4, 3)
    bulbs(b, (17, -14.6, 17), (36, -14.6, 17), 2.2, 9)
    bulbs(b, (36, -14.6, 17), (36, 18, 17), 2.4, 9)
    rail(b, [(17, -14.4, 1.4), (23, -14.4, 1.4), (29.5, -14.4, 1.4), (36, -14.4, 1.4)], 3.6)
    rail(b, [(-36, -14.4, 1.4), (-29, -14.4, 1.4), (-22, -14.4, 1.4)], 3.6)
    for i in range(2):
        b.box((-3, -16.3 - 1.2 * i, 0), (15, 1.6, 0.95 - 0.45 * i), DECK)
    palm(b, 25.5, 7.6, 38, 12.5, 7, 0.3, 0.12, 12, z=1.0)
    bush(b, -32, -11, 2.8, LEAF, RED, 2, 1.0)
    return b


def surf_school():
    """The school for surfers"""
    b = B(61)
    h = H(b, -6, 2)
    P.deck(b, (-25, 0, 1.0), (13, 0, 1.0), 30, np.array(DECK) * 1.1, 1.0)
    house(b, h, -4, 0, 1.0, 17, 30, 13, (0.05, 0.24, 0.52))
    gable(h, -4, 0, 14, 17, 30, 9.5, STRAW, (0.05, 0.24, 0.52), False, 3.2, 0.9, pattern=33, id=1, rough=0.95)
    h.box(4.7, -5.5, 4.6, (0.5, 13, 7.0), WHITE)                       # the open counter
    h.box(4.9, -5.5, 5.2, (0.5, 11.8, 5.8), (0.10, 0.065, 0.04))
    h.box(6.0, -5.5, 4.4, (2.4, 13, 0.6), (0.52, 0.32, 0.15), pattern=3)
    beam(b, h(5.2, -5.5, 11.7), h(9.0, -5.5, 13.2), 13, 0.4, WHITE)
    for v in (-11, 0):
        h.bar((5.2, v, 8), (8.6, v, 13.0), 0.18, WHITE, 4)
    person(b, -10, -1.6, 0.0, SUN, NAVY, 1, 2.2, size=1.3, arms=((1.3, -0.8, 3.0), (1.3, 0.8, 3.0)))
    door(h, 4.6, 7.5, 1.0, SUN)
    ring(b, h(6.8, -1.4, 19.0), 2.5, 0.75, WHITE, RED, (0, 1, 0.55), 20, 6, **shiny)
    t = B(1)                                                          # a sign: a wave
    a = np.linspace(0, 1, 15)
    top = np.stack([-8 + 16 * a, 0 * a, 2.0 + 3.2 * np.maximum(np.sin(a * 2.4 * math.pi), 0) * (0.5 + 0.7 * a) + 0.8], 1)
    for y, n in ((-0.3, -1), (0.3, 1)):
        sheet(t, np.stack([top * (1, 0, 0) + (0, y, 0), top * (1, 0, 0.55) + (0, y, 0), top * (1, 0, 0.55) + (0, y, 0), top + (0, y, 0)]), np.array([(0.04, 0.34, 0.46), (0.04, 0.34, 0.46), WHITE, WHITE])[:, None] * np.ones((1, 15, 1)), away=np.array((0, -50.0 * n, 0)), shade=1.0, rough=0.6)
    for x in (-6, 6):
        t.bar((x, 0.5, -4.5), (x, 0.5, 2), 0.35, WOOD, 5)
    put(b, t, h(-3.5, 6.4, 24.0), 1.0, 0)
    b.bar((8.5, 5.5, 9.0), (22, 5.5, 9.0), 0.4, OLD, 5)
    for x in (10, 21.5):
        b.bar((x, 5.5, 0), (x, 5.5, 9.4), 0.45, OLD, 6)
    for i, (c, e, long) in enumerate(((RED, WHITE, 17), (WHITE, TEAL, 20), (SUN, CORAL, 18), (TEAL, WHITE, 15.5))):
        board(b, (10.4 + 3.6 * i, 2.8, 0), 0.05, long, c, e, 0.2)
    for i, (x, y, c) in enumerate(((-13, -13.5, WHITE), (-2, -14.5, CORAL), (9, -12.8, SUN))):   # a lesson on the sand
        P.egg(b, (x, y, 0.45), np.array((1.35, 0.3, 0)), np.array((0, 0, 0.38)), np.array((-1.2, 5.6, 0)), c, 9, 8, rough=0.2, coat=0.9)
        person(b, x, y, 1.3, NAVY, NAVY, i, 0.8, size=1.25, arms=((0.4, -2.0, 3.7), (0.4, 2.0, 3.7)), legs=((0.9, -0.5, 0), (-0.9, 0.5, 0)))
    flag(b, (24.5, -3, 0), 31, 8, 5.5, CORAL, WHITE, r=0.3)
    flag(b, (-28.5, -6, 0), 24, 6.5, 4.6, SUN, NAVY, r=0.28)
    tufts(b, ((-28, 4), (-27, -9), (25, 5), (17, -9)), 6)
    return b


def harbour():
    """The house at the little harbour, with a crane and nets"""
    b = B(62)
    h = H(b, -8, 4)
    patch(b, 0, 0, 36, 19, 0.35, np.array(STONE) * 0.95, 30, 0.05, pattern=3)
    blue = (0.04, 0.17, 0.40)
    h.box(0, 0, 0, (17, 27, 21), (0.82, 0.79, 0.71), pattern=4)
    h.box(0, 0, 0, (17.6, 27.6, 2.2), STONE, pattern=3)
    h.box(0, 0, 11.4, (17.5, 27.5, 0.6), blue)
    gable(h, 0, 0, 21, 17, 27, 9.0, (0.60, 0.14, 0.06), (0.82, 0.79, 0.71), False, 1.6, 0.7)
    h.box(1, 17.5, 0, (12, 9, 13), blue, **planks)
    gable(h, 1, 17.5, 13, 12, 9, 5, (0.60, 0.14, 0.06), blue, True, 1.0, 0.6)
    h.box(-2, -10.5, 24, (7.0, 7.0, 13), (0.82, 0.79, 0.71), pattern=4)      # a small tower with a clock
    b.lathe(h(-2, -10.5, 37), [(5.4, 0), (0.05, 8.0)], (0.60, 0.14, 0.06), 4, False, math.pi / 4, pattern=33, id=3)
    b.ball(h(-2, -10.5, 45), 0.6, SUN, 7, metal=1.0, rough=0.3)
    t = B(1)
    for r, c in ((2.4, blue), (2.0, WHITE)):
        sheet(t, [[(k * r * math.cos(a), -0.1 * (2.6 - r), k * r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 17)] for k in (0.01, 1)], c, away=np.array((0, 9.0, 0)), shade=1.0)
    beam(t, (0, -0.2, 0), (0.9, -0.2, 0.9), 0.12, 0.3, DARK)
    beam(t, (0, -0.2, 0), (-0.2, -0.2, 1.7), 0.12, 0.25, DARK)
    put(b, t, h(1.65, -10.5, 32.8))
    door(h, 8.6, 0, 0, blue, WHITE, 4.6, 8.4)
    for v in (-8.5, 8.5):
        window(h, 8.5, v, 3.6, 4.0, 5.0, WHITE, blue)
    for v in (-8.5, 0, 8.5):
        window(h, 8.5, v, 13.2, 3.8, 5.0, WHITE, blue, v == 0)
    window(h, 7.0, 17.5, 4.0, 5, 4.6)
    lantern(b, -4.0, -6.5, 9.0)
    b.bar((21, -2, 0), (21, -2, 17), 0.8, (0.70, 0.42, 0.04), 7, rough=0.4)      # the crane
    beam(b, (18, -1.2, 15.0), (32, -5.0, 20.5), 1.0, 1.1, (0.80, 0.50, 0.04))
    b.bar((21, -2, 9), (27, -3.6, 18.2), 0.35, (0.70, 0.42, 0.04), 5)
    b.bar((31.6, -4.9, 20.2), (31.6, -4.9, 9.8), 0.12, DARK, 4)
    crate(b, 31.6, -4.9, 0.2, (4.4, 4.0, 3.0), (0.42, 0.50, 0.54), 5.6, 6, 0.8)
    for dx, dy in ((-2, -1.8), (2, -1.8), (2, 1.8), (-2, 1.8)):
        b.bar((31.6 + dx, -4.9 + dy, 8.4), (31.6, -4.9, 10.2), 0.07, DARK, 3)
    for i, (x, y, z) in enumerate(((13, -9.5, 0), (17.0, -9.8, 0), (15.0, -9.5, 3.0))):
        crate(b, x, y, 0.1 * i, (4.0, 3.4, 3.0), (0.50, 0.54, 0.56) if i else None, z)
    for x, y in ((-26, -8), (-29.4, -6.6), (-26.6, -4.0)):
        barrel(b, x, y, 1.9, 4.8, (0.05, 0.28, 0.42) if x < -29 else WOOD)
    b.ball((-18.5, -12.5, 0.2), 4.2, (0.08, 0.26, 0.22), 12, squash=0.5, bumps=0.2, pattern=3, rough=1.0)
    for i in range(6):
        b.ball((-22.6 + 1.9 * i, -14.8 + 0.6 * (i % 2), 0.9), 0.85, (RED, WHITE, SUN)[i % 3], 6, **shiny)
    t = Builder(60, SKY, GROUND, 1)
    hull(t, 17, 6.4, 3.6, WHITE, (0.76, 0.28, 0.05), 3)
    put(b, t, (3.0, -14.0, 0.5), 1.0, 0.08, back=-0.12)
    person(b, 21, -13, 0.3, (0.80, 0.50, 0.04), NAVY, 2, 0.3, size=1.35, hat=(0.80, 0.50, 0.04))
    P.gull(b, h(8.0, 12, 21.5), -0.8, 0.5)
    return b


def light_tower():
    """A lighthouse on rocks with the house of its keeper"""
    b = B(63)
    for x, y, s, k in ((-6, 3, 15.5, 0.55), (8, 5, 12, 0.55), (-19, 5, 8, 0.7), (20, 3, 7, 0.75), (-13, -9, 6.5, 0.6), (3, -10, 6.0, 0.5), (13, -8, 5, 0.7), (-24, -4, 4.5, 0.6)):
        P.crag(b, (x, y, 0), s, b.rng, np.array((0.36, 0.285, 0.21)) * b.rng.uniform(0.9, 1.15), k, 16 if s > 10 else 12, up=(0.14, 0.29, 0.05) if s > 7 else None)
    p, z0, tall = (-6.0, 3.0), 6.0, 38.0
    b.cylinder((*p, 5.0), 9.6, 2.6, STONE, 18, pattern=3)
    rad = lambda t: 6.6 - 2.6 * t ** 0.8
    for i in range(6):
        t = np.linspace(i / 6, (i + 1) / 6, 2)
        b.lathe((*p, z0), [(rad(q), q * tall) for q in t], (0.03, 0.19, 0.46) if i % 2 else (0.86, 0.84, 0.78), 20, rough=0.45, coat=0.3, shade=1.0)
    h = H(b, *p, z0)
    door(h, 6.2, 0, 1.4, NAVY, WHITE, 3.0, 6.4)
    for t in (0.42, 0.70):
        window(h, rad(t) - 0.1, 0, t * tall, 2.0, 3.0)
    z = z0 + tall
    b.lathe((*p, z), [(3.9, -1.6), (6.0, 0), (6.0, 0.8), (0.1, 0.81)], (0.84, 0.82, 0.77), 18, shade=1.0)
    dots = [(p[0] + 5.7 * math.cos(a), p[1] + 5.7 * math.sin(a), z + 0.8) for a in np.linspace(0, 2 * math.pi, 13)]
    rail(b, dots, 2.8, NAVY, 0.15)
    b.cylinder((*p, z + 0.8), 3.2, 1.3, (0.84, 0.82, 0.77), 12, shade=1.0)
    b.cylinder((*p, z + 2.0), 2.1, 4.6, (2.6, 2.1, 1.1), 10, pattern=255)
    for i in range(8):
        a = i * math.pi / 4
        b.bar((p[0] + 3.0 * math.cos(a), p[1] + 3.0 * math.sin(a), z + 2.0), (p[0] + 3.0 * math.cos(a), p[1] + 3.0 * math.sin(a), z + 6.8), 0.2, NAVY, 4)
    b.lathe((*p, z + 6.7), [(4.1, 0), (3.8, 0.6), (2.5, 2.5), (0.7, 3.8), (0.1, 4.0)], (0.03, 0.19, 0.46), 16, rough=0.35, coat=0.6, shade=1.0)
    b.ball((*p, z + 10.9), 0.75, (0.75, 0.55, 0.2), 8, rough=0.3, metal=1.0)
    g = H(b, 11, 4, 5.0, 0.12)
    house(b, g, 0, 0, 0, 10, 14, 9.5, (0.84, 0.80, 0.70))
    gable(g, 0, 0, 9.5, 10, 14, 5.5, (0.80, 0.36, 0.05), (0.84, 0.80, 0.70), False, 1.2, 0.6)
    door(g, 5.0, 3.6, 0, NAVY, WHITE, 3.2, 6.6)
    window(g, 5.0, -3.0, 2.8, 3.4, 3.8, WHITE, NAVY, True)
    g.box(-1, 4.4, 12, (2, 2, 5.5), (0.50, 0.18, 0.10))
    for i in range(6):
        b.box((-6 + 0.8 * i, -5.0 - 1.6 * i, 0), (5.0, 2.2, 6.2 - 1.05 * i), (0.52, 0.46, 0.38), pattern=3)
    rail(b, [(-3.0 + 0.8 * i, -5.0 - 1.6 * i, 6.2 - 1.05 * i) for i in (0, 2, 4)], 2.8)
    person(b, 4.2, -13.6, 0.4, (0.80, 0.50, 0.04), NAVY, 2, 0, size=1.3, hat=WHITE, arms=((0.4, -1.0, 2.4), (0.8, 1.3, 5.6)))
    bush(b, 19, -3, 3.0, LEAF, SUN, 2)
    P.gull(b, (20, 3, 5.0), -1.9, 0.5)
    tufts(b, ((-15, -3), (14, -12), (-9, -13), (24, 0)), 5)
    return b


def bungalow(b, x, y, turn, wall, roof_c, shut, legs, w, d, high, rise, straw_=True):
    """A house to spend a holiday in, on posts, with a terrace and stairs"""
    h = H(b, x, y, 0, turn)
    y0 = 7.0
    for u in (-d / 2 + 1, d / 2 - 1, d / 2 + y0 - 1):
        for v in (-w / 2 + 1, 0, w / 2 - 1):
            h.bar((u, v, 0), (u, v, legs), 0.6, OLD, 6, pattern=3)
    P.deck(b, h(y0 / 2, -w / 2 - 0.6, legs + 0.8), h(y0 / 2, w / 2 + 0.6, legs + 0.8), d + y0, DECK, 0.9)
    z = legs + 0.8
    house(b, h, 0, 0, z, d, w, high, wall)
    door(h, d / 2, 0, z, shut)
    for v in (-w * 0.32, w * 0.32):
        window(h, d / 2, v, z + 2.8, 3.4, 4.0, WHITE, shut, True)
    if straw_:
        P.roof(h, y0 / 2 - 0.5, 0, z + high, d + y0 + 3, w + 5, rise, roof_c, 0.55)
    else:
        gable(h, y0 / 2 - 0.5, 0, z + high, d + y0, w, rise, roof_c, wall, False, 1.6, 0.7)
    e = d / 2 + y0 - 0.5
    for v in (-w / 2, -3.0, 3.0, w / 2):
        h.bar((e, v, z), (e, v, z + high), 0.35, WHITE, 5)
    for f in (-1, 1):
        rail(b, [h(d / 2, f * w / 2, z), h(e, f * w / 2, z), h(e, f * (w / 4 + 1.5), z), h(e, f * 3.0, z)], 3.2)
    n = max(int(z / 1.3), 2)
    for i in range(n):
        h.box(e + 0.8 + 1.0 * (n - i - 0.5), 0, z * (i + 0.45) / n, (1.35, 5.0, 0.4), np.array(DECK) * (1.25 + 0.15 * (i % 2)), bottom=False)
    for v in (-2.7, 2.7):
        beam(b, h(e, v, z - 0.3), h(e + n + 0.8, v, 0.2), 0.35, 1.0, WHITE)
        h.bar((e, v, z + 3.2), (e + n + 0.6, v, 3.2), 0.2, WHITE, 5)
        h.bar((e + n + 0.6, v, 0), (e + n + 0.6, v, 3.3), 0.24, WHITE, 5)
    return h, z, e


def bungalows():
    """Two holiday houses, one higher than the other"""
    b = B(64)
    h, z, e = bungalow(b, -17, 3, 0.06, (0.82, 0.25, 0.12), STRAW, WHITE, 5.2, 24, 15, 10.5, 10)
    person(b, -26.5, -10.4, 0.2, WHITE, BLUE, 1, 6.0, size=1.25, arms=((0.8, -1.2, 5.4), (0.4, 1.0, 2.4)))
    h, z, e = bungalow(b, 16.5, 5, -0.06, (0.20, 0.50, 0.40), np.array(STRAW) * (1.05, 0.95, 0.8), (0.84, 0.66, 0.30), 11.5, 21, 14, 10.5, 11)
    lounger(b, 14, 2.5, 0.2, SUN)
    b.bar((29.5, 3, 0), (29.5, 3, 11), 0.4, WOOD, 5)
    b.bar((31.8, -8, 0), (31.8, -8, 11), 0.4, WOOD, 5)
    q = np.linspace(-1, 1, 9)
    cloth(b, [[(30.6 + 1.1 * -u + s * 1.3, -2.5 + 5.2 * u, 4.0 + 5.0 * u * u) for s in (-1, 0, 1)] for u in q], CORAL, 0.8)
    palm(b, 0.5, 2.9, 42, 13, 8, 1.4, 0.10, 12)
    palm(b, -34, 4, 27, 11, 8, 2.8, 0.2, 11)
    bush(b, -31, -7.5, 3.0, LEAF, SUN, 2)
    bush(b, -3.0, -7, 2.6, (0.13, 0.32, 0.05), RED, 2)
    for i in range(5):
        b.cylinder((-0.5 + 1.0 * math.sin(i * 0.9), -9.5 - 1.6 * i, 0), 1.25, 0.3, STONE, 8, pattern=3)
    board(b, (6.0, -4.5, 0), 0.25, 17, WHITE, BLUE, 0.13)
    tufts(b, ((-36, -3), (25, -11), (34, 5)), 5)
    return b


def hotel():
    """A hotel in white and yellow, with balconies and a garden on the roof"""
    b = B(65)
    h = H(b, 0, 5)
    wall = (0.86, 0.60, 0.22)
    patch(b, 0, 0, 33, 18, 0.35, CREAM, 30, 0.05, pattern=3)
    h.box(0, 5, 0, (18, 32, 34), wall, pattern=4)
    h.box(0, -16, 0, (16, 13, 25), (0.86, 0.82, 0.73), pattern=4)
    for z in (11, 22.5):
        h.box(0, 5, z, (18.8, 32.8, 0.8), WHITE)
        h.box(11.5, 5, z, (6.0, 32, 0.8), WHITE)
        for v in (-10.6, 0, 10.6):                                   # balconies
            window(h, 9.0, 5 + v, z + 0.8, 6.0, 7.6)
        dots = [h(14.2, 5 + v, z + 0.8) for v in np.linspace(-15.7, 15.7, 7)]
        rail(b, [h(9, -10.7, z + 0.8)] + dots + [h(9, 20.7, z + 0.8)], 3.3, WHITE, 0.2)
        for v in (-5.3, 5.3):
            h.box(11.5, 5 + v, z + 0.8, (5.6, 0.5, 9.6), WHITE)
    for v in (-10.7, 20.7):
        for z in (0, 11.8, 23.3):
            h.box(14.0, v, z, (0.8, 0.8, 11 if z else 11), WHITE)
    h.box(11.5, 5, 33.3, (6.5, 33, 0.8), WHITE)
    person(b, 13, -4.0, 0.2, CORAL, WHITE, 1, 11.8, size=1.2, arms=((0.8, -1.3, 5.6), (0.6, 1.0, 3.2)))
    for z in (4.0, 12.5, 19.0):
        for v in (-19, -13):
            window(h, 8.0, v, z, 3.0, 4.4, WHITE, (0.05, 0.36, 0.40))
    h.box(9.2, 5, 0, (0.6, 12, 9.0), WHITE)                            # the way in
    h.box(9.4, 5, 0, (0.6, 10.4, 8.0), DARK, **glass)
    h.box(9.6, 5, 0, (0.6, 0.5, 8.0), WHITE)
    awning(b, 5, -5.0, 10.4, 13, 5.5, (0.05, 0.36, 0.40), WHITE, 1.6, 6)
    for v in (-7.5, 17.5):
        window(h, 9.0, v, 1.4, 5.0, 6.6)
        bush(b, v, -6.4, 1.9, LEAF, RED, 1, 0.8)
        b.cylinder((v, -6.4, 0), 1.6, 1.7, CORAL, 9, r2=1.9)
    h.box(0, 5, 34, (19, 33, 1.6), WHITE)
    h.box(0, -16, 25, (17, 14, 1.4), WHITE)
    umbrella(b, 13, 0, 5.6, 9.5, RED, WHITE, 0.08, -1.57, 10, 35.0)
    umbrella(b, -17, 1, 4.6, 8.0, SUN, WHITE, 0.08, -1.57, 8, 26.0)
    palm(b, 0, 2, 13, 7.5, 6, 0.5, 0.15, 10, 0, 34.5)
    bush(b, 6.0, -2.0, 1.8, LEAF, SUN, 1, 35.0)
    person(b, -13, -1.5, 0.1, BLUE, WHITE, 0, 26.0, size=1.2)
    h.box(-4, 14, 35.4, (8, 9, 7.5), (0.86, 0.82, 0.73), pattern=4)
    h.box(-4, 14, 42.9, (9, 10, 0.9), CORAL)
    flag(b, (24, 5, 0), 40, 7, 4.8, BLUE, WHITE, r=0.3)
    palm(b, -27, -4, 23, 11.5, 7, 2.6, 0.12, 11)
    person(b, 5, -13.5, 0.5, WHITE, NAVY, 3, 0.3, size=1.25)
    b.box((8.4, -13.8, 0.3), (2.6, 1.5, 3.0), (0.60, 0.30, 0.08), 0.3, rough=0.5)
    return b


def pool():
    """A pool with a slide that turns once around"""
    b = B(66)
    a = np.linspace(0, 2 * math.pi, 41)
    X, Y = 30 * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.8 * (1 + 0.05 * np.sin(2 * a)), -2 + 13.5 * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.8 * (1 - 0.18 * np.cos(a * 2 + 0.6))
    patch(b, 0, 0, 43, 19, 0.4, (0.66, 0.54, 0.39), 34, 0.03, pattern=3)
    line = lambda k, z: np.stack([X * k, -2 + (Y + 2) * k, z + 0.105 * ((Y + 2) * k + 15) * (z > 0.5)], 1)   # it leans to the board a little, else nobody sees the water from so low
    sheet(b, np.stack([line(1.12, 0.3), line(1.11, 1.2), line(1.10, 1.45), line(1.0, 1.45), line(0.99, 0.9)]), np.array([(0.62, 0.52, 0.38), (0.62, 0.52, 0.38), WHITE, WHITE, (0.05, 0.30, 0.45)])[:, None] * np.ones((1, 41, 1)), away=np.array((0, -2, -30.0)), sharp=True, rough=0.4)
    sheet(b, np.stack([line(k, 1.05) for k in (0.001, 0.55, 0.9, 1.0)]), np.array([(0.01, 0.30, 0.46), (0.015, 0.40, 0.54), (0.04, 0.52, 0.60), (0.14, 0.62, 0.66)])[:, None] * np.ones((1, 41, 1)), up=True, rough=0.05, coat=1.0, shade=1.0)
    c = (-24.0, 9.5)                                                  # the tower of the slide
    for x in (-3, 3):
        for y in (-3, 3):
            b.bar((c[0] + x, c[1] + y, 0), (c[0] + x, c[1] + y, 18.5), 0.4, WHITE, 6)
    b.box((*c, 11.6), (7.2, 7.2, 0.7), DECK)
    b.lathe((*c, 18.2), [(6.0, 0), (0.05, 4.4)], RED, 4, False, math.pi / 4)
    for i in range(7):
        b.bar((c[0] - 3.6, c[1] - 1.6, 1.4 + 1.6 * i), (c[0] - 3.6, c[1] + 1.6, 1.4 + 1.6 * i), 0.2, WHITE, 4)
    person(b, c[0], c[1] - 1.0, 0.9, CORAL, BLUE, 1, 12.3, size=1.1, arms=((0.3, -1.6, 5.0), (0.3, 1.6, 5.0)))
    t = np.linspace(0, 1, 30)
    w = -0.6 + t * 2 * math.pi * 1.02
    way = np.stack([c[0] + 11.0 + 7.4 * np.cos(w + math.pi) * (1 - 0.0 * t), c[1] - 6.5 + 6.6 * np.sin(w + math.pi), 12.0 - 9.0 * t ** 0.9], 1)
    way = np.vstack([[(c[0] + 2.0, c[1] - 1.5, 12.2)], way, [way[-1] + (0.5, -4.0, -0.7)]])
    d = np.gradient(way, axis=0)
    s = np.stack([-d[:, 1], d[:, 0], 0 * d[:, 0]], 1)
    s /= np.linalg.norm(s, axis=1)[:, None]
    e = np.linspace(-1, 1, 7)
    S = way[:, None] + s[:, None] * (1.75 * np.sin(e * 1.5))[None, :, None] + np.array((0, 0, 1.0)) * (1.6 * (1 - np.cos(e * 1.5)))[None, :, None]
    sheet(b, S, (0.88, 0.58, 0.05), up=True, shade=1.0, **shiny)
    sheet(b, S + (0, 0, -0.12), (0.86, 0.42, 0.04), away=way.mean(0) + (0, 0, 60), shade=0.9, **shiny)
    for i in (7, 14, 21):
        b.bar((way[i][0], way[i][1], 0.3), way[i] - (0, 0, 0.1), 0.35, WHITE, 5)
    person(b, 2, -3, 0.3, CORAL, RED, 0, 0, size=1.0, arms=((0.6, -1.4, 5.4), (0.6, 1.4, 5.4)))
    person(b, 12, 2, -0.6, SUN, RED, 3, 0, size=1.0)
    ring(b, (12, 2, 3.2), 1.5, 0.6, RED, WHITE, (0, -0.1, 1), 14, 6, **shiny)
    ring(b, (20, -6, 2.2), 1.9, 0.75, SUN, WHITE, (0, -0.1, 1), 16, 6, **shiny)
    for x, c2 in ((8, (0.05, 0.40, 0.44)), (17, CORAL), (34.5, SUN)):
        lounger(b, x, 13.0 if x < 30 else 6, 0, c2, 0.4)
    umbrella(b, 12.5, 14.5, 6.0, 13, (0.05, 0.40, 0.44), WHITE, 0.1, -1.57, 10)
    umbrella(b, 36.5, 9.0, 6.0, 12, SUN, WHITE, 0.1, -1.57, 10)
    person(b, 17, 10.6, 0, BLUE, BLUE, 2, 2.2, lying=1.15)
    palm(b, 25.5, 11.7, 17.5, 9.5, 7, 0.4, 0.15, 11)
    for x in (30.5, 33.0):
        tube(b, [(x, -5, 1.6), (x, -5, 4.6), (x + 0.0, -4.2, 5.4), (x, -3.0, 4.6), (x, -3.0, 0.6)], 0.2, (0.7, 0.7, 0.7), 5, metal=1.0, rough=0.2)
    return b


def promenade():
    """The way along the sea with an ice cream shop"""
    b = B(67)
    patch(b, 0, 0, 47, 17, 0.5, (0.60, 0.49, 0.36), 34, 0.02, pattern=3)
    for i in range(10):                                               # waves in the stones
        x = -39 + 8.7 * i
        q = np.linspace(-15, 15, 7) if abs(x) < 34 else np.linspace(-8, 8, 7)
        for k in range(6):
            b.quad([(x + 1.6 * math.sin(q[k] * 0.42), q[k], 0.6), (x + 1.8 + 1.6 * math.sin(q[k] * 0.42), q[k], 0.6), (x + 1.8 + 1.6 * math.sin(q[k + 1] * 0.42), q[k + 1], 0.6), (x + 1.6 * math.sin(q[k + 1] * 0.42), q[k + 1], 0.6)], (0.26, 0.20, 0.15), rough=0.8)
    h = H(b, -12, 6)
    pink = (0.86, 0.50, 0.36)
    h.box(0, 0, 0.5, (15, 26, 15), pink, pattern=4)
    h.box(0, 0, 15.5, (16.2, 27.2, 1.3), WHITE)
    h.box(0, 0, 16.8, (14, 25, 1.0), pink)
    h.box(7.4, -3, 5.0, (0.5, 16, 7.0), WHITE)
    h.box(7.6, -3, 5.6, (0.5, 14.8, 5.8), (0.13, 0.09, 0.06))
    h.box(8.4, -3, 4.4, (3.0, 16.6, 0.7), WHITE, **shiny)
    h.box(8.2, -3, 0.5, (1.6, 16, 3.9), (0.05, 0.42, 0.42), **planks)
    for i in range(6):
        b.ball(h(8.6, -8.5 + 2.2 * i, 5.3), 0.85, ((0.62, 0.30, 0.16), CREAM, (0.72, 0.10, 0.08), (0.30, 0.56, 0.40), (0.28, 0.12, 0.05), SUN, WHITE)[i], 6)
    awning(b, -15, -1.2, 14.4, 18, 7.5, (0.05, 0.42, 0.42), WHITE, 2.6, 8)
    door(h, 7.4, 9.4, 0.5, (0.05, 0.42, 0.42))
    cone(b, -17, 4.0, 17.8, 6.4, (0.80, 0.24, 0.16))
    cone(b, -7.6, 4.5, 17.8, 4.6, (0.34, 0.16, 0.07))
    person(b, -15, 1.0, 0, WHITE, WHITE, 2, 2.0, size=1.3, hat=WHITE, arms=((1.6, -0.6, 4.2), (1.0, 1.0, 3.2)))
    person(b, -17.5, -6.4, math.pi, BLUE, CORAL, 0, 0.5, size=1.25)
    person(b, -13.8, -6.0, math.pi - 0.4, SUN, TEAL, 1, 0.5, size=0.9, arms=((1.0, -0.5, 4.8), (0.3, 1.0, 2.4)))
    for x in (6.5, 39.5, -39.5):
        lantern(b, x, -9.0 if x > 0 else -4, 20, z=0.5, r=1.4)
        for f in (-1, 1):
            b.bar((x, (-9.0 if x > 0 else -4), 17), (x + f * 2.6, (-9.0 if x > 0 else -4), 18.4), 0.2, NAVY, 4)
    for i in range(3):                                                # a bench
        b.box((17, -5.6 + 0.8 * i, 2.6), (9, 0.65, 0.3), WOOD, pattern=3)
        b.box((17, -3.4 + 0.15 * i, 3.3 + 0.95 * i), (9, 0.3, 0.7), WOOD, pattern=3)
    for x in (13.4, 20.6):
        b.box((x, -4.6, 0.5), (0.5, 3.0, 2.1), NAVY)
        b.bar((x, -3.3, 2.5), (x, -2.9, 6.0), 0.2, NAVY, 4)
    person(b, 15.2, -4.6, 0.1, TEAL, NAVY, 3, 2.9, sit="chair", size=1.2)
    person(b, 18.6, -4.6, -0.2, CORAL, WHITE, 1, 2.9, sit="chair", size=1.2, hat=STRAW)
    for f, y in ((1, 12.5),):                                          # the balustrade behind
        b.box((22, y, 0.5), (36, 1.8, 0.8), WHITE)
        b.box((22, y, 4.6), (36, 1.8, 0.8), WHITE)
        for i in range(8):
            b.lathe((5.5 + 4.69 * i, y, 1.3), [(0.4, 0), (0.75, 1.0), (0.32, 2.4), (0.6, 3.3)], WHITE, 5)
    for x, tall in ((28, 34), (-32, 29)):
        b.cylinder((x, 4.5, 0.4), 3.4, 1.4, STONE, 9, pattern=3)
        palm(b, x, 4.5, tall, 12.5, 6, 0.4, 0.06, 10, z=1.4)
        for i in range(5):
            a = i * 1.257
            b.ball((x + 2.3 * math.cos(a), 4.5 + 2.3 * math.sin(a), 2.0), 0.9, (RED, SUN)[i % 2], 4, pattern=21)
    person(b, 32, -7.5, -0.9, SUN, NAVY, 0, 0.5, size=1.25, legs=((1.0, -0.4, 0), (-0.9, 0.4, 0)))
    return b


def grove():
    """High palms with hammocks between them"""
    b = B(68)
    patch(b, 0, 1, 31, 15, 0.7, LAWN, 28, 0.11)
    at = ((-23, 2, 41, 2.9), (-7, 4, 54, 1.9), (9, -1, 46, 0.5), (24, 3, 35, 0.2), (1, 10, 34, 2.6))
    for x, y, tall, lean in at:
        palm(b, x, y, tall, 8 + tall * 0.13, 7, lean, 0.12, 10, 2)
        b.ball((x, y, 0.4), 2.4, (0.30, 0.22, 0.12), 9, squash=0.35, pattern=3)
    for (x0, y0, x1, y1), c, e in (((-21.8, 2, -8.2, 4), SUN, CORAL), ((10.6, -1, 22.6, 3), (0.05, 0.34, 0.50), WHITE)):
        q = np.linspace(0, 1, 11)
        d = np.array((y0 - y1, x1 - x0)) / math.hypot(x1 - x0, y1 - y0)
        W = np.array([[(x0 + (x1 - x0) * (0.14 + 0.72 * u) + d[0] * v * (1 - 0.7 * (2 * u - 1) ** 4), y0 + (y1 - y0) * (0.14 + 0.72 * u) + d[1] * v * (1 - 0.7 * (2 * u - 1) ** 4), 3.6 + 3.6 * (2 * u - 1) ** 2 + 0.25 * v * v) for v in (-1.9, -0.9, 0, 0.9, 1.9)] for u in q])
        col = np.where((np.arange(11) % 2 == 0)[:, None, None], c, e) * np.ones((11, 5, 1))
        sheet(b, W, col, up=True, sharp=True, shade=1.0, rough=0.9)
        sheet(b, W - (0, 0, 0.1), col * 0.7, away=np.array((0, 0, 90.0)), sharp=True, rough=0.9)
        for p, m in (((x0, y0), W[0, 2]), ((x1, y1), W[-1, 2])):
            b.bar((*p, 9.2), m, 0.12, WHITE, 3)
    t = Builder(20, SKY, GROUND, 1)
    person(t, 0, 0, 0, TEAL, NAVY, 2, lying=1.42, hat=STRAW, size=1.45, arms=((0.6, -0.4, 2.8), (0.6, 0.4, 2.8)))
    put(b, t, (-11.6, 3.4, 4.2), 1.0, math.pi / 2 + 0.14)
    for x, y, s, f in ((-28, -4, 3.4, RED), (-14, 9, 4.2, None), (16, 9, 4.0, SUN), (28, -3, 3.2, WHITE), (3, -9, 2.2, CORAL)):
        bush(b, x, y, s, np.array(LEAF) * b.rng.uniform(0.85, 1.3), f, 1 if f else 2, many=5)
    P.crag(b, (-15, -8, 0), 3.0, b.rng, (0.38, 0.30, 0.22), 0.7, 10)
    b.box((-1.5, -5.6, 0.6), (5.0, 3.4, 0.4), WOOD, 0.1, pattern=3)
    crate(b, -1.5, -5.6, 0.1, (3.6, 2.4, 1.6), (0.86, 0.40, 0.03), 1.0)
    person(b, 13.0, -9.0, 0.4, CORAL, WHITE, 1, 0.6, size=1.25, hat=STRAW)
    tufts(b, ((-20, -8), (20, -9), (8, -10), (-30, 3), (31, 3)), 5)
    return b


def garden():
    """Dunes with grass, a way of boards and a crooked fence"""
    b = B(69)
    for x, y, rx, ry, high in ((-22, 5, 19, 12, 6.5), (20, 7, 23, 11, 8.0), (-2, 12, 16, 7, 4.5), (33, -5, 10, 8, 3.5), (-35, -5, 8, 7, 3.0)):
        a, q = np.linspace(0, 2 * math.pi, 19), np.linspace(0, 1, 5)[:, None]
        rim = 1 + 0.08 * np.sin(3 * a + x) + 0.05 * np.sin(5 * a + y)
        sheet(b, np.stack([x + (q + 0.001) * rx * rim * np.cos(a), y + (q + 0.001) * ry * rim * np.sin(a), high * (0.5 + 0.5 * np.cos(math.pi * q)) * np.ones(19)], 2), np.array(SAND) * 1.08, up=True, shade=0.95, **land)
    hill = lambda x, y: max(sum(high * (0.5 + 0.5 * math.cos(math.pi * min(math.hypot((x - a) / rx, (y - c) / ry), 1))) for a, c, rx, ry, high in ((-22, 5, 19, 12, 6.5), (20, 7, 23, 11, 8.0), (-2, 12, 16, 7, 4.5), (33, -5, 10, 8, 3.5), (-35, -5, 8, 7, 3.0))) * 0.9 - 0.2, 0)
    for i in range(21):
        x, y = b.rng.uniform(-38, 38), b.rng.uniform(-4, 14)
        if abs(x - 1) > 5 or y > 11:
            P.tuft(b, (x, y, hill(x, y)), b.rng, b.rng.uniform(4.5, 8.5), 9)
    for i in range(11):
        t = i / 10
        x, y = 2.5 * math.sin(t * 3.2) - 1, -15.5 + 25 * t
        b.box((x, y, 0.15 + 0.9 * t), (7.2, 1.85, 0.45), np.array(DECK) * b.rng.uniform(0.85, 1.2), -0.10 * math.cos(t * 3.2), pattern=3)
    for side, xs in ((-1, np.linspace(-38, -7, 8)), (1, np.linspace(6, 39, 9))):                     # the fence
        last = None
        for i, x in enumerate(xs):
            y = -9.0 + 1.6 * math.sin(x * 0.17) + (2.5 if side > 0 else 0)
            z, lean = hill(x, y), b.rng.uniform(-0.7, 0.7)
            top = np.array((x + lean, y, z + 5.4 + b.rng.uniform(-0.5, 0.5)))
            b.bar((x, y, z - 0.2), top, 0.42, (0.58, 0.50, 0.40), 4, pattern=3)
            if last is not None:
                for k in (0.42, 0.82):
                    b.bar(last[0] * (1 - k) + last[1] * k, np.array((x, y, z)) * (1 - k) + top * k, 0.24, (0.62, 0.54, 0.43), 3, pattern=3)
            last = np.array((x, y, z)), top
    for x, y, s, f in ((-28, 1, 3.0, RED), (-12, 3, 2.6, SUN), (13, 3, 2.8, CORAL), (27, 2, 3.4, WHITE)):
        bush(b, x, y, s, np.array((0.13, 0.27, 0.07)) * b.rng.uniform(0.9, 1.3), f, 2, hill(x, y) - 0.5, 4)
    b.box((21, 8, 7.8), (9, 0.8, 0.35), WOOD, pattern=3)
    b.box((21, 7.1, 7.8), (9, 0.8, 0.35), WOOD, pattern=3)
    b.box((21, 8.8, 9.2), (9, 0.3, 1.0), WOOD, pattern=3)
    for x in (17.5, 24.5):
        b.box((x, 7.8, 5.8), (0.5, 2.2, 2.1), NAVY)
        b.box((x, 8.9, 7.6), (0.4, 0.3, 2.4), NAVY)
    person(b, 19.6, 7.5, 0.1, WHITE, BLUE, 1, 8.1, sit="chair", size=1.25, hat=STRAW)
    person(b, 22.8, 7.5, -0.1, CORAL, NAVY, 0, 8.1, sit="chair", size=1.25)
    palm(b, -31, 9, 15, 9.5, 7, 2.8, 0.25, 11, z=3.0)
    person(b, 0.4, -6, 2.9, SUN, TEAL, 2, 0.8, size=1.25, legs=((0.9, -0.4, 0), (-0.8, 0.4, 0)))
    P.gull(b, (-38 + 31 * 5 / 7, -9.0 + 1.6 * math.sin((-38 + 31 * 5 / 7) * 0.17), 5.4 + hill(-15.9, -9)), -1.2, 0.5)
    return b


def lagoon():
    """A pond with a wooden bridge and long-legged birds"""
    b = B(70)
    patch(b, 0, 0, 44, 19, 1.0, LAWN, 32, 0.05)
    a = np.linspace(0, 2 * math.pi, 41)
    rim = 1 + 0.10 * np.sin(2 * a + 0.8) + 0.07 * np.sin(3 * a)
    shore = lambda k, z: np.stack([k * 33 * rim * np.cos(a), -1.5 + k * 12.5 * rim * np.sin(a), z + 0.10 * (k * 12.5 * rim * np.sin(a) + 13)], 1)
    sheet(b, np.stack([shore(1.12, 1.0), shore(1.05, 1.35), shore(0.98, 1.05)]), np.array(SAND) * 0.95, up=True, **land)
    sheet(b, np.stack([shore(k, 1.18) for k in (0.001, 0.6, 0.9, 1.02)]), np.array([(0.01, 0.20, 0.26), (0.015, 0.28, 0.32), (0.04, 0.42, 0.42), (0.16, 0.50, 0.44)])[:, None] * np.ones((1, 41, 1)), up=True, rough=0.05, coat=1.0, shade=1.0)
    t = np.linspace(-1, 1, 15)                                        # the bridge
    way = np.stack([9 + 21 * t, 3 + 1.0 * t, 1.4 + 7.2 * (1 - t * t)], 1)
    for i in range(14):
        P.deck(b, way[i], way[i + 1], 6.0, np.array(DECK) * (0.9 + 0.2 * (i % 2)), 0.5)
    for f in (-1, 1):
        side = way[::2] + (0, 2.8 * f, 0)
        rail(b, side, 3.6, (0.72, 0.12, 0.05), 0.28)
        for k in (4, 10):
            b.bar((way[k][0], way[k][1] + 2.4 * f, 0.6), way[k] + (0, 2.4 * f, -0.4), 0.45, WOOD, 6, pattern=3)
    person(b, 9, 2.4, 0.1, WHITE, CORAL, 1, 8.6, size=1.25, hat=STRAW, arms=((1.5, -0.6, 3.8), (1.5, 0.6, 3.8)))
    for x, y, turn, s, up in ((-20, -5, 0.9, 1.0, True), (-13.5, -2, 1.3, 1.15, True), (-24, 2.5, -1.0, 0.95, False)):
        h, c = H(b, x, y, 0.8, turn), (0.88, 0.36, 0.28)
        P.egg(b, h(0, 0, 6.0 * s), np.array((-h.s, h.c, 0)) * 1.2 * s, np.array((0, 0, 1.25)) * s, np.array((-h.c * 2.2, -h.s * 2.2, -0.35)) * s, c, 8, 8, shade=1.0)
        neck = [(1.4, 0, 6.4), (2.7, 0, 7.4), (2.0, 0, 9.0), (2.4, 0, 10.6), (3.3, 0, 10.7)] if up else [(1.4, 0, 6.2), (3.0, 0, 6.8), (3.9, 0, 5.0), (3.7, 0, 2.8), (3.9, 0, 1.8)]
        tube(b, [h(*(np.array(q) * s)) for q in neck], (0.55, 0.42, 0.36, 0.36, 0.42), c, 6, shade=1.0)
        head = np.array(neck[-1]) * s
        b.ball(h(*head), 0.62 * s, c, 7, shade=1.0)
        h.bar(tuple(head + (0.4, 0, -0.1)), tuple(head + ((1.3, 0, -0.9) if up else (0.7, 0, -1.2))), 0.24 * s, (0.05, 0.04, 0.04), 5)
        h.bar((0, 0.3, 0), (0, 0.3, 5.2 * s), 0.17, (0.80, 0.30, 0.22), 4)
        tube(b, [h(0, -0.3, 5.2 * s), h(0.4, -0.4, 2.9 * s), h(-1.2, -0.3, 2.6 * s) if up else h(0.3, -0.4, 0)], 0.17, (0.80, 0.30, 0.22), 4)
    for x, y, s in ((-4, -7, 1.8), (-1, -5.4, 1.3), (17, -7, 1.7), (20.5, -5.6, 1.4), (-9, 5.6, 1.6)):   # leaves of water lilies
        g = np.linspace(0.35, 2 * math.pi - 0.1, 10)
        b.add(np.vstack([(x, y, 1.42 + 0.10 * (y + 14.5)), np.stack([x + s * np.cos(g), y + s * np.sin(g), 1.42 + 0.10 * (y + s * np.sin(g) + 14.5)], 1)]), np.tile((0, 0, 1), (11, 1)), [(0, i, i + 1) for i in range(1, 10)], (0.10, 0.34, 0.08), rough=0.4, shade=1.0)
        if s > 1.5:
            b.lathe((x, y, 1.5 + 0.10 * (y + 14.5)), [(0.15, 0), (0.7, 0.5), (0.45, 0.9)], WHITE, 6, shade=1.0)
    for x, y in ((-30, 7), (-27, 9.5), (27, 7.5), (32, 5), (30, -10), (-31, -8), (-33, -5)):
        for i in range(9):
            q = np.array((x, y, 0.8)) + (b.rng.normal() * 1.2, b.rng.normal() * 0.8, 0)
            e = q + (b.rng.normal() * 0.8, 0, b.rng.uniform(5, 9.5))
            b.bar(q, e, 0.13, (0.20, 0.36, 0.08), 3)
            if i % 3 == 0:
                b.bar(e - (0, 0, 0.2), e + (0, 0, 1.5), 0.34, (0.26, 0.13, 0.05), 5)
    for x, y, s in ((-36, 1, 2.6), (24, -12.5, 2.4), (28, -13, 1.6), (-10, -14, 2.0), (4, 12, 2.2)):
        P.crag(b, (x, y, 0.3), s, b.rng, (0.40, 0.34, 0.27), 0.75, 10)
    palm(b, -35, 9, 18, 10.5, 7, 2.8, 0.25, 12)
    palm(b, 37, 8, 14, 9, 7, 0.4, 0.2, 11)
    bush(b, 36, -4, 3.0, LEAF, CORAL, 2)
    return b


def wheel():
    """A big wheel with gondolas, and the little house for tickets"""
    b = B(71)
    P.deck(b, (-29, 1, 1.2), (29, 1, 1.2), 25, DECK, 1.2)
    c, R = np.array((-3.0, 4.0, 33.5)), 23.0
    for y in (-2.6, 2.6):
        ring(b, c + (0, y, 0), R, 0.45, WHITE, RED, (0, 1, 0), 32, 4, rough=0.4)
        ring(b, c + (0, y, 0), R * 0.55, 0.28, WHITE, None, (0, 1, 0), 20, 4, rough=0.4)
        for i in range(10):
            a = i * math.pi / 5 + 0.2
            b.bar(c + (0, y, 0), c + (R * math.cos(a), y, R * math.sin(a)), 0.26, WHITE, 4, rough=0.4)
        for f in (-1, 1):
            b.bar((c[0] + f * 13, c[1] + 1.8 * y, 1.0), c + (0, y * 1.5, 0), 0.85, (0.04, 0.22, 0.50), 6, **shiny)
        b.bar((c[0] - 8.6, c[1] + 1.65 * y, 12), (c[0] + 8.6, c[1] + 1.65 * y, 12), 0.45, (0.04, 0.22, 0.50), 5, **shiny)
    b.bar(c - (0, 4.8, 0), c + (0, 4.8, 0), 1.3, SUN, 10, **shiny)
    b.ball(c - (0, 4.8, 0), 2.0, SUN, 10, **shiny)
    for i in range(10):
        a = i * math.pi / 5 + 0.2
        p = c + (R * math.cos(a), 0, R * math.sin(a))
        one = (RED, SUN, (0.04, 0.40, 0.42), WHITE, (0.86, 0.36, 0.05))[i % 5]
        b.bar(p - (0, 2.7, 0), p + (0, 2.7, 0), 0.25, WHITE, 4)
        b.bar(p, p - (0, 0, 5.0), 0.2, WHITE, 4)
        b.lathe(p - (0, 0, 6.6), [(0.9, 0), (2.1, 0.7), (2.3, 2.4), (2.0, 2.4)], one, 9, **shiny)
        b.lathe(p - (0, 0, 1.9), [(2.6, 0), (1.6, 0.9), (0.05, 1.3)], one, 9, shade=1.0)
        if i % 2:
            b.ball(p - (0, 0.6, 3.3), 0.7, SKINS[i % 4], 6)
            b.lathe(p - (0, 0.6, 4.9), [(0.8, 0), (0.6, 1.2)], (SUN, BLUE, WHITE)[i % 3], 6)
    h = H(b, 23, 2, 1.2)
    house(b, h, 0, 0, 0, 7.5, 8.5, 9.5, (0.05, 0.40, 0.42))
    b.lathe(h(0, 0, 9.5), [(7.0, 0), (0.05, 6.5)], RED, 4, False, math.pi / 4)
    window(h, 3.75, 0, 3.4, 4.4, 4.2)
    awning(b, 23, -1.8, 9.0, 8.5, 3.6, SUN, WHITE, 1.2, 6)
    flag(b, h(0, 0, 15.6), 4.5, 3.6, 2.2, SUN)
    rail(b, [(x, -10.6, 1.2) for x in (-28, -21, -14, -7)], 3.6, (0.04, 0.22, 0.50))
    rail(b, [(x, -10.6, 1.2) for x in (0, 7, 14)], 3.6, (0.04, 0.22, 0.50))
    for x, y, top, low, who, s in ((21, -6.5, CORAL, NAVY, 0, 1.25), (18, -7.4, SUN, BLUE, 1, 0.95), (14.8, -6.6, WHITE, TEAL, 3, 1.3)):
        person(b, x, y, 2.4, top, low, who, 1.2, size=s)
    for i in range(2):
        b.box((-3.5, -12.4 - 1.4 * i, 0), (6, 1.6, 0.85 - 0.4 * i), DECK)
    bush(b, -25.5, -5.5, 2.6, LEAF, SUN, 2, 1.0)
    return b


def cliff():
    """High rocks with water that falls into a pool"""
    b = B(72)
    green = (0.14, 0.32, 0.05)
    for x, y, s, k, n in ((-17, 6, 16, 1.75, 14), (15, 7, 15, 1.45, 14), (-1, 11, 13, 2.0, 13), (-29, 3, 9.5, 1.25, 12), (28, 4, 10, 1.15, 12), (-22, -6, 6.5, 0.9, 10), (20, -5, 6, 0.8, 10)):
        P.crag(b, (x, y, 0), s, b.rng, np.array((0.66, 0.42, 0.23)) * b.rng.uniform(0.88, 1.15), k, n, 15, green)
    u, t = np.linspace(-1, 1, 7), np.linspace(0, 1, 16)
    U, T = np.meshgrid(u, t)
    b.box((-1, 7.5, 0), (15, 8, 27.5), (0.44, 0.28, 0.16), pattern=33, id=5)
    fall = lambda wide, x, y, z: np.stack([x + U * wide * (1 + 0.35 * T), y - 2.8 * np.minimum(T / 0.15, 1) - 2.0 * T + 0.35 * np.cos(U * 6), 1.0 + (z - 1.0) * np.where(T < 0.12, 1.0 - 0.02 * T, 1 - (np.maximum(T - 0.12, 0) / 0.88) ** 1.15)], 2)
    for wide, x, y, z in ((3.8, -1.5, 5.6, 28.0), (1.3, 5.0, 4.6, 20.0)):
        sheet(b, fall(wide, x, y, z), (0.30, 0.42, 0.42), away=np.array((x, 90.0, 10)), pattern=38, rough=0.35, shade=1.0)
        v = b.v[-1]
        v["pos"][:, 3], v["stuff"][:, 3] = np.round((110 + T.ravel() * 130) / 2500 * 32767), np.round(110 + (U.ravel() + 1) * 50)
    a = np.linspace(0, 2 * math.pi, 31)
    rim = 1 + 0.10 * np.sin(3 * a) + 0.05 * np.sin(5 * a + 1)
    shore = lambda k, z: np.stack([1 + k * 18 * rim * np.cos(a), -6 + k * 8.5 * rim * np.sin(a), z + 0.13 * (z > 0) * (k * 8.5 * rim * np.sin(a) + 9)], 1)
    sheet(b, np.stack([shore(1.14, 0), shore(1.05, 0.9), shore(0.98, 0.6)]), np.array(SAND) * 0.92, up=True, **land)
    sheet(b, np.stack([shore(k, 0.75) for k in (0.001, 0.6, 0.9, 1.02)]), np.array([(0.02, 0.36, 0.42), (0.02, 0.40, 0.46), (0.05, 0.50, 0.50), (0.26, 0.60, 0.54)])[:, None] * np.ones((1, 31, 1)), up=True, rough=0.05, coat=1.0, shade=1.0)
    for i in range(7):                                                # foam at its foot
        b.ball((-1.5 + b.rng.uniform(-5.5, 7.5), 0.2 - b.rng.uniform(0, 2.2), 0.8), b.rng.uniform(0.8, 1.6), (0.80, 0.85, 0.85), 6, squash=0.5, bumps=0.2, rough=0.9, shade=1.0)
    for x, y, s in ((-16, -11, 2.8), (-12.5, -13, 1.7), (15, -13.5, 2.2), (18.5, -11, 3.0), (6, -14.6, 1.4)):
        P.crag(b, (x, y, 0), s, b.rng, (0.42, 0.32, 0.22), 0.7, 8)
    for x, y, z, tall, lean in ((-18, 6, 24, 17, 2.6), (15, 7, 18, 19, 0.5), (28, 3, 9, 12, 0.0)):
        palm(b, x, y, tall, 9.5, 6, lean, 0.22, 11, z=z)
    for x, y, z, s in ((-10, 3, 21, 3.4), (-22, 2, 18, 3.4), (9, 3, 17, 3.2), (6, 7, 26.5, 3.0), (-8, 8, 26.5, 3.2), (-26, -7, 0.5, 2.8), (25, -6, 0.5, 2.8)):
        bush(b, x, y, s, np.array(LEAF) * b.rng.uniform(0.85, 1.35), RED if z < 1 else None, 1, z - 1.0)
    person(b, 9, -9, 0.4, CORAL, CORAL, 1, -1.2, size=1.25, arms=((0.6, -1.5, 5.2), (0.6, 1.5, 5.2)))
    person(b, -9, -15.5, 2.4, SUN, BLUE, 0, 0, size=1.25)
    return b


def camp():
    """A holiday bus and a tent"""
    b = B(73)
    patch(b, 0, 0, 40, 17, 0.4, (0.24, 0.34, 0.08), 34, 0.07)
    t, c = Builder(60, SKY, GROUND, 1), (0.80, 0.26, 0.06)
    side = np.array([(-12, 1.8), (12, 1.8), (12.3, 7.0), (11.0, 8.0), (9.0, 13.2), (7.6, 14.0), (-11, 14.0), (-12, 13.0)])
    m = side.mean(0)
    for a in range(len(side)):
        e = (a + 1) % len(side)
        mid = (side[a, 1] + side[e, 1]) / 2
        P_ = [(side[a, 0], -4.6, side[a, 1]), (side[a, 0], 4.6, side[a, 1]), (side[e, 0], 4.6, side[e, 1]), (side[e, 0], -4.6, side[e, 1])]
        t.quad(P_, DARK if a == 3 else c if mid < 7.5 else WHITE, **(glass if a == 3 else shiny))
    for f in (-1, 1):
        for lo, hi, col in ((1.8, 7.6, c), (7.6, 14.0, WHITE)):
            xs = [(-12, lo), (12.2 if lo < 5 else 11.2, lo), (11.4 if lo < 5 else 7.8, hi), (-12 if lo < 5 else -11.4, hi)]
            t.add([(x, f * 4.6, z) for x, z in xs], np.tile((0, f, 0.1), (4, 1)), [(0, 1, 2), (0, 2, 3)], col, **shiny)
        t.box((0, f * 4.62, 7.3), (23.4, 0.2, 0.5), WHITE)
        for x, w in ((-9.0, 4.2), (-3.6, 5.2), (2.2, 5.2)):
            t.box((x, f * 4.6, 8.8), (w, 0.3, 3.7), DARK, **glass)
            t.box((x, f * 4.72, 8.9), (w * 0.2, 0.2, 3.4), CORAL)
        t.add([(5.6, f * 4.76, 8.8), (9.6, f * 4.76, 8.8), (7.6, f * 4.76, 12.5), (5.6, f * 4.76, 12.5)], np.tile((0, f, 0), (4, 1)), [(0, 1, 2), (0, 2, 3)], DARK, **glass)
        for x in (-7.4, 7.4):
            t.bar((x, f * 3.4, 2.0), (x, f * 4.9, 2.0), 2.05, (0.03, 0.03, 0.03), 14, rough=0.9)
            for r_, cc in ((2.05, (0.035, 0.035, 0.035)), (1.15, WHITE)):
                sheet(t, [[(x + k * r_ * math.cos(a), f * (4.96 - 0.02 * r_), 2.0 + k * r_ * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 13)] for k in (0.01, 1)], cc, away=np.array((x, 0, 2.0)), rough=0.6)
        t.ball((12.2, f * 3.1, 5.2), 0.95, (0.92, 0.88, 0.72), 9, **glass)
    t.box((12.2, 0, 1.6), (0.9, 9.6, 1.0), WHITE, **shiny)
    for y, cc, ee in ((-2.4, SUN, RED), (0.6, WHITE, BLUE)):
        s = Builder(60, SKY, GROUND, 1)
        board(s, (0, 0, 0), math.pi / 2, 18, cc, ee, 0.0)
        put(t, s, (-10.5, y, 14.9), 1.0, 0.0, side=math.pi / 2)
    for x in (-6, 3):
        t.box((x, 0, 14.0), (0.5, 8.6, 0.5), DARK)
    put(b, t, (-15, 5, 0.3), 1.0, 0.12 + math.pi)
    awning(b, -15, 0.2, 12.8, 14, 7.5, SUN, WHITE, 1.8, 8)
    for x in (-21.6, -8.4):
        b.bar((x, -7.2, 0), (x, -7.2, 11.0), 0.25, WOOD, 5)
    h = H(b, 19, 3, 0.3, 0.15)                                         # the tent
    A, E, top = 8.0, 9.0, 13.0
    green = np.array((0.05, 0.36, 0.40))
    for f in (-1, 1):
        for i in range(4):
            u0, u1 = -A + 4 * i, -A + 4 * (i + 1)
            for d, k in ((0, 1.0), (-0.15, 0.55)):
                Q = [h(u0, f * (E + d), 0), h(u1, f * (E + d), 0), h(u1, 0, top + d), h(u0, 0, top + d)]
                b.quad(Q if (f > 0) == (d == 0) else Q[::-1], (green if i % 2 else np.array(CREAM)) * k, rough=0.85, shade=1.0)
    b.add([h(-A, -E, 0), h(-A, E, 0), h(-A, 0, top)], np.tile((0, 1, 0), (3, 1)), [(0, 1, 2)], green)
    b.quad([h(-A + 0.3, -E, 0), h(-A + 0.3, E, 0), h(-A + 0.3, 0.1, top - 0.2), h(-A + 0.3, -0.1, top - 0.2)], (0.10, 0.08, 0.05), rough=0.9)
    for f in (-1, 1):
        b.add([h(A, f * E, 0), h(A + 1.0, f * 3.4, 0), h(A, 0, top)], np.tile(h(1, 0, 0) - h(0, 0, 0), (3, 1)), [(0, 1, 2)], np.array(CREAM), rough=0.85, shade=1.0)
        h.bar((A, f * E, 0), (A, 0, top), 0.25, WOOD, 5)
    h.box(3, 0, 0, (9, 7, 1.0), CORAL, rough=0.95)
    for x, y in ((3.5, -9), (31.5, -7), (4.5, 9)):
        b.bar((x, y, 0), (x, y, 16.5), 0.3, WOOD, 5)
    bulbs(b, (4.5, 9, 16), (3.5, -9, 16), 2.2, 8)
    bulbs(b, (3.5, -9, 16), (31.5, -7, 16), 3.2, 12)
    table(b, -14, -6.8, 0.4)
    person(b, -11.0, -6.8, -math.pi / 2, WHITE, BLUE, 1, 2.1, sit="chair", size=1.25, arms=((1.4, -0.5, 3.2), (1.3, 0.5, 3.0)))
    person(b, 8.5, -8.0, 0.4, CORAL, NAVY, 0, 0.4, size=1.25, hat=STRAW)
    lounger(b, 27, -9.5, 0.3, CORAL, 0.4)
    bush(b, 35, 4, 3.4, LEAF, WHITE, 2)
    bush(b, -36, 3, 3.0, (0.13, 0.30, 0.05), RED, 2)
    return b


def boat_yard():
    """A sailing boat on trestles gets new paint"""
    b = B(74)
    t = Builder(120, SKY, GROUND, 5)
    P.boat(t, (0, 0, 0), 0.0, 42, (0.04, 0.16, 0.38), WHITE, RED, 1.05, False)
    t.box((-1, 0, -7.0), (13, 0.9, 6.5), (0.62, 0.10, 0.05), taper=1.25)
    t.box((-19.5, 0, -4.5), (3.5, 0.6, 6.0), (0.62, 0.10, 0.05))
    tube(t, [(4.0, 0.2, 8.8), (-4, 0.5, 8.9), (-17, 1.3, 8.4)], (0.7, 1.3, 0.6), WHITE, 7, rough=0.9)
    put(b, t, (-3, 5, 10.2), 1.0, 0.10)
    for x in (-15, -2, 9):
        for f in (-1, 1):
            b.bar((x, 5 + f * 6.8, 0), (x, 5 + f * 2.2, 9.6), 0.5, WOOD, 6, pattern=3)
        b.box((x, 5, 2.6), (1.0, 11.5, 0.9), WOOD, pattern=3)
    b.box((-4, 5, 0), (22, 3.0, 3.2), WOOD, pattern=3)
    for f in (-1, 1):                                                 # the ladder
        b.bar((-11 + 1.3 * f, -5.0, 0), (-11 + 1.3 * f, -0.4, 16.5), 0.25, SUN, 5)
    for i in range(8):
        b.bar((-12.3, -4.6 + 0.53 * i, 1.6 + 1.85 * i), (-9.7, -4.6 + 0.53 * i, 1.6 + 1.85 * i), 0.2, SUN, 4)
    person(b, -11, -3.2, math.pi, WHITE, NAVY, 0, 7.0, size=1.3, arms=((1.6, -0.6, 4.6), (1.0, 1.3, 5.6)))
    person(b, 5.5, -3.4, math.pi + 0.3, (0.80, 0.50, 0.04), BLUE, 3, 0, size=1.35, hat=WHITE, arms=((1.7, -0.5, 5.0), (0.4, 1.0, 2.4)))
    for x, y, c in ((2.2, -5, RED), (3.8, -6.2, WHITE), (9.4, -5.6, BLUE)):
        b.cylinder((x, y, 0), 0.75, 1.5, c, 8, rough=0.3)
    h = H(b, 28, 7, 0, -0.12)                                          # the shed
    house(b, h, 0, 0, 0, 14, 15, 12, (0.58, 0.44, 0.28))
    gable(h, 0, 0, 12, 14, 15, 6.5, (0.10, 0.30, 0.34), (0.58, 0.44, 0.28), True, 1.4, 0.7)
    h.box(7.1, 0, 0, (0.5, 9.5, 9.6), WHITE)
    h.box(7.3, 0, 0, (0.5, 8.3, 8.9), (0.09, 0.06, 0.04))
    ring(b, h(7.6, 0, 14.6), 1.5, 0.45, RED, WHITE, (math.sin(-0.12), -1, 0), 16, 6)
    barrel(b, 20.5, -4, 1.9, 4.8, (0.05, 0.30, 0.42))
    crate(b, 35, -5, 0.2, (5, 3.6, 3.0), None)
    crate(b, 35.4, -5.1, 0.5, (3.6, 3.0, 2.4), WHITE, 3.0)
    t = Builder(60, SKY, GROUND, 1)                                   # a boat upside down
    hull(t, 15, 5.8, 3.6, (0.05, 0.42, 0.40), WHITE, 0)
    q = Builder(60, SKY, GROUND, 1)
    put(q, t, (0, 0, 0), 1.0, 0, back=math.pi)
    put(b, q, (22, -10.5, 3.7), 1.0, 0.12)
    tufts(b, ((-26, -3), (-24, 9), (12, -9), (38, 1), (-19, -6)), 6)
    P.crag(b, (-28, 2, 0), 3.2, b.rng, (0.40, 0.33, 0.26), 0.75, 12)
    return b


def pirate():
    """A playground: a wooden ship to climb on, and swings"""
    b = B(75)
    patch(b, 0, 0, 40, 18, 0.35, (0.66, 0.46, 0.24), 32, 0.05, pattern=3)
    t = Builder(90, SKY, GROUND, 2)
    hull(t, 40, 13, 9.5, (0.36, 0.19, 0.08), (0.74, 0.48, 0.14), 0, (0.42, 0.27, 0.14))
    x = np.linspace(-0.9, 0.8, 9)
    P.deck(t, (-17.5, 0, 6.0), (15, 0, 6.0), 9.0, DECK, 0.4)
    t.box((-14.5, 0, 5.5), (9.5, 10.0, 7.0), (0.36, 0.19, 0.08), **planks)
    rail(t, [(-19, -4.8, 12.5), (-14.5, -4.8, 12.5), (-10, -4.8, 12.5), (-10, 4.8, 12.5), (-14.5, 4.8, 12.5), (-19, 4.8, 12.5)], 3.0, (0.74, 0.48, 0.14), 0.28)
    for v in (-16.6, -12.6):
        t.box((v, -5.0, 8.0), (2.4, 0.3, 2.6), (0.74, 0.48, 0.14))
        t.box((v, -5.1, 8.35), (1.8, 0.3, 1.9), DARK, **glass)
    for v in (-6, -1, 4, 9):
        k = 1 if v < 0 else np.maximum(1 - (v / 20) ** 2.4, 0) ** 0.8
        ring(t, (v, -6.25 * k, 5.2), 0.9, 0.3, (0.74, 0.48, 0.14), None, (0.15 * (v > 5), -1, 0), 10, 4)
    t.bar((0, 0, 5), (0, 0, 40), 0.75, WOOD, 7, pattern=3)
    t.cylinder((0, 0, 29.5), 2.2, 2.8, (0.36, 0.19, 0.08), 10, r2=2.8, **planks)
    t.bar((0, 0, 26.5), (0, 0, 26.6), 0.1, WOOD, 3)
    for z, w in ((26.5, 10), (13.0, 11)):
        t.bar((-w * 0.94, -0.9, z), (w * 0.94, -0.9, z), 0.42, WOOD, 6)
    q = np.linspace(-1, 1, 11)
    W = np.array([[(u * (9.2 + 0.9 * k) * (1 - 0.05 * math.sin(k * math.pi)), -1.2 - 3.2 * math.sin(k * math.pi) * (1 - 0.35 * u * u), 26.2 - 12.8 * k - 0.8 * (1 - u * u) * k) for u in q] for k in np.linspace(0, 1, 7)])
    col = np.where((np.arange(11) % 2 == 0)[None, :, None], (0.74, 0.10, 0.04), WHITE) * np.ones((7, 1, 1))
    sheet(t, W, col, away=np.array((0, 60.0, 20)), sharp=True, rough=0.85, shade=1.0)
    sheet(t, W + (0, 0.1, 0), col * 0.7, away=np.array((0, -60.0, 20)), sharp=True, rough=0.85, shade=1.0)
    t.bar((17.5, 0, 9), (25.5, 0, 14), 0.5, WOOD, 6, pattern=3)
    for f in (-1, 1):
        t.bar((0, 0, 29), (-9.6 * 0.4 + 6, f * 5.6, 9.0), 0.13, (0.2, 0.17, 0.12), 3)
        t.bar((0, 0, 29), (-6, f * 6.0, 9.0), 0.13, (0.2, 0.17, 0.12), 3)
    t.bar((0, 0, 39), (24.8, 0, 13.6), 0.12, (0.2, 0.17, 0.12), 3)
    flag(t, (0, 0, 38), 5, 6, 3.6, SUN, NAVY, WOOD, 0.2)
    put(b, t, (-11, 5, 0.1), 1.0, 0.10)
    person(b, -10.6, 3.2, 0.2, CORAL, BLUE, 0, 30.5, size=1.0, arms=((0.6, -1.4, 5.2), (0.6, 1.0, 4.4)))
    person(b, -26, 2.0, 0.3, SUN, NAVY, 1, 12.6, size=1.1)
    person(b, -4, 3.0, -0.1, TEAL, RED, 2, 6.1, size=1.0, arms=((0.4, -1.5, 5.0), (0.4, 1.5, 5.0)))
    way = np.array([(2.0, 0.6, 7.4), (4.0, -2.4, 6.8), (6.0, -5.6, 4.0), (8.0, -8.8, 1.6), (9.4, -11.2, 1.0)])   # the slide
    e = np.linspace(-1, 1, 7)
    d = np.gradient(way, axis=0)
    s = np.stack([-d[:, 1], d[:, 0], 0 * d[:, 0]], 1) / np.hypot(d[:, 0], d[:, 1])[:, None]
    S = way[:, None] + s[:, None] * (1.7 * e)[None, :, None] + np.array((0, 0, 1.0)) * (1.0 * e ** 4)[None, :, None]
    sheet(b, S, (0.05, 0.44, 0.46), up=True, shade=1.0, **shiny)
    sheet(b, S - (0, 0, 0.12), (0.03, 0.30, 0.32), away=np.array((5, -5, 60.0)), **shiny)
    for x in (18, 34):                                                # swings
        for f in (-1, 1):
            b.bar((x, 3 + 5 * f, 0), (x, 3, 14), 0.42, (0.74, 0.48, 0.14), 6)
    b.bar((17, 3, 14), (35, 3, 14), 0.42, (0.74, 0.48, 0.14), 6)
    for x, sw in ((22.5, -3.4), (29.5, 2.4)):
        z = 14 - math.sqrt(10.6 ** 2 - sw ** 2)
        for f in (-1, 1):
            b.bar((x + 1.2 * f, 3, 14), (x + 1.2 * f, 3 + sw, z), 0.09, DARK, 3)
        b.box((x, 3 + sw, z - 0.2), (2.9, 1.3, 0.3), RED)
        person(b, x, 3 + sw, 0, SUN if sw < 0 else WHITE, BLUE, 1 if sw < 0 else 3, z + 0.1, sit="chair", size=1.0, arms=((0.2, -1.2, 4.2), (0.2, 1.2, 4.2)))
    person(b, 14, -10, -0.5, WHITE, CORAL, 0, 0.3, size=1.3, hat=STRAW)
    ball(b, (22, -9, 1.7), 1.5)
    bush(b, 38, 6, 3.4, LEAF, SUN, 2)
    return b


def old_houses():
    """Three narrow painted houses of the fishers, wall to wall"""
    b = B(76)
    patch(b, 0, -1, 32, 17, 0.4, (0.55, 0.45, 0.33), 30, 0.03, pattern=3)
    for i, (x, w, d, high, rise, wall, shut, roof_c, front) in enumerate(((-18.5, 16, 17, 23, 8, (0.80, 0.33, 0.17), (0.05, 0.30, 0.34), (0.52, 0.17, 0.08), True), (-1.5, 18, 19, 32, 8.5, (0.10, 0.36, 0.50), WHITE, (0.60, 0.22, 0.10), True), (17, 19, 16, 18.5, 7.0, (0.84, 0.66, 0.30), (0.10, 0.34, 0.16), (0.52, 0.17, 0.08), False))):
        h = H(b, x, 5 + (19 - d) / 2 - (1.0 if i == 1 else 0))
        h.box(0, 0, 0, (d, w, high), wall, pattern=4)
        h.box(0, 0, 0, (d + 0.5, w + 0.3, 2.0), STONE, pattern=3)
        h.box(0.1, 0, 10.6, (d + 0.3, w + 0.05, 0.6), WHITE)
        gable(h, 0, 0, high, d, w, rise, roof_c, wall, front, 0.9, 0.7)
        door(h, d / 2, -w * 0.24, 0.2, shut if i != 1 else SUN, WHITE, 3.8, 8.0)
        window(h, d / 2, w * 0.22, 3.6, 4.2, 4.8, WHITE, None if i == 1 else shut, True)
        for z in np.arange(12.6, high - 5, 9.0):
            for v in (-w * 0.24, w * 0.24):
                window(h, d / 2, v, z, 3.0, 5.0, WHITE, shut, i != 1)
        if front:
            ring(b, h(d / 2 + 0.1, 0, high + 2.6), 1.1, 0.25, WHITE, None, (0, 1, 0), 12, 4)
            b.lathe(h(d / 2 + 0.05, 0, high + 2.6), [(0.01, -1.0), (0.9, 0), (0.01, 1.0)], DARK, 8, squash=0.1)
        h.box(-2, w * 0.28, high + rise * 0.3, (2.2, 2.2, 7.0), (0.50, 0.20, 0.11), pattern=3)
        h.box(-2, w * 0.28, high + rise * 0.3 + 7.0, (2.8, 2.8, 0.7), STONE)
    h = H(b, -1.5, 4)                                                 # a balcony on the middle house
    h.box(10.8, 0, 20.6, (4.0, 13, 0.7), WHITE)
    rail(b, [h(9.5, -6.3, 21.3), h(12.6, -6.3, 21.3), h(12.6, 0, 21.3), h(12.6, 6.3, 21.3), h(9.5, 6.3, 21.3)], 3.2, WHITE, 0.2)
    awning(b, 21.2, -3.0, 9.6, 9.5, 4.5, RED, WHITE, 1.6, 6)
    a, e = np.array((-13, -4.8, 18.5)), np.array((-7.2, -6.6, 20.0))
    q = between((9.6, -5.2, 17.0), (23.5, -3.4, 16.6), 8)                    # washing on a line
    for i in range(7):
        b.bar(q[i], q[i + 1], 0.07, WHITE, 3)
        if 0 < i < 6:
            m = (q[i] + q[i + 1]) / 2
            b.box((m[0], m[1], m[2] - 2.6), (1.6, 0.15, 2.6), (WHITE, RED, SUN, (0.05, 0.36, 0.50), WHITE)[i - 1], rough=0.9)
    table(b, 9.0, -11, 0.4, shade=CORAL)
    person(b, 12.1, -11, -math.pi / 2, WHITE, NAVY, 2, 2.1, sit="chair", size=1.25, arms=((1.4, -0.5, 3.2), (1.3, 0.5, 3.0)))
    lantern(b, -10.6, -9.5, 13, z=0.4, r=1.1)
    for x in (-25, -14.5, 27):
        b.cylinder((x, -6.4, 0.3), 1.4, 1.8, CORAL, 9, r2=1.8)
        bush(b, x, -6.4, 1.8, LEAF, RED if x < 0 else WHITE, 1, 1.4, 6)
    person(b, -19, -12, 0.3, SUN, BLUE, 1, 0.4, size=1.3)
    palm(b, 30, 4, 27, 11.5, 8, 0.3, 0.12, 11)
    return b


def balloon():
    """A balloon ready to fly, held by ropes"""
    b = B(80)
    patch(b, 0, 0, 28, 16, 0.4, LAWN, 28, 0.08)
    c, R, k = np.array((0, 2.0, 38.0)), 17.0, 16
    t = np.linspace(-1.35, math.pi / 2, 11)
    r, z = R * np.cos(t) * np.where(t < 0, 1 - 0.18 * (t / 1.45) ** 2, 1), R * np.sin(t) * np.where(t < 0, 1.22, 1)
    for i in range(k):
        g = np.linspace(i, i + 1, 3) * 2 * math.pi / k
        Q = np.stack([c[0] + np.outer(r, np.cos(g)), c[1] + np.outer(r, np.sin(g)), c[2] + np.repeat(z[:, None], 3, 1)], 2)
        band = np.where((np.abs(t + 0.12) < 0.26)[:, None, None], np.array(WHITE), np.array(SUN if i % 2 else (0.80, 0.22, 0.05)))
        sheet(b, Q, np.repeat(band, 3, 1), away=c, sharp=True, rough=0.6, shade=1.0)
    b.box((0, 2, 0.4), (6.4, 5.4, 4.6), (0.46, 0.27, 0.11), taper=1.08, pattern=33, id=3)
    b.box((0, 2, 5.0), (7.2, 6.2, 0.7), (0.30, 0.16, 0.07))
    for x in (-3, 3):
        for y in (-0.6, 4.6):
            b.bar((x, y, 5.4), (x * 1.1, 2 + (y - 2) * 1.2, 18.6), 0.16, DARK, 4)
    b.cone((0, 2, 10.5), 0.9, 4.5, (2.8, 1.4, 0.25), 7, pattern=255)
    b.cylinder((0, 2, 9.2), 1.2, 1.4, (0.5, 0.5, 0.5), 8, metal=1.0, rough=0.3)
    person(b, -1.2, 1.2, 0.1, WHITE, NAVY, 2, 1.8, size=1.2, arms=((0.6, -1.3, 5.6), (0.8, 0.8, 3.4)))
    for x, y in ((-22, -6), (22, -7), (-20, 11), (21, 11)):
        b.bar((x * 0.22, 2, 5.4), (x, y, 0.4), 0.14, WHITE, 3)
        b.ball((x, y, 1.1), 1.5, (0.60, 0.44, 0.24), 8, squash=0.8, rough=0.95)
        flag(b, (x, y, 0), 6.5, 3.4, 2.0, RED if y > 0 else BLUE, r=0.13)
    for x, y, top, low, who, s in ((-9, -8, CORAL, BLUE, 0, 1.25), (-6.4, -8.6, SUN, RED, 1, 0.9), (10, -7, TEAL, WHITE, 3, 1.3)):
        person(b, x, y, math.pi * (0.9 if x < 0 else 1.1), top, low, who, 0.4, size=s)
    bush(b, 24, 3, 2.6, LEAF, SUN, 2)
    return b


def chapel():
    """A small white church with a round blue roof"""
    b, white, blue = B(81), (0.88, 0.86, 0.80), (0.03, 0.22, 0.52)
    patch(b, 0, 0, 34, 18, 0.5, (0.66, 0.56, 0.42), 30, 0.05, pattern=3)
    h = H(b, 4, 5, 0.3)
    h.box(0, 0, 0, (22, 24, 17), white, pattern=4)
    h.box(0, 0, 17, (23, 25, 1.0), white)
    b.cylinder(h(0, 0, 18), 9.4, 4.5, white, 20, pattern=4)
    b.lathe(h(0, 0, 22.5), [(9.9, 0), (9.6, 0.8), (8.9, 3.6), (6.8, 6.9), (3.7, 9.0), (0.05, 9.8)], blue, 20, rough=0.3, coat=0.6, shade=1.0)
    b.lathe(h(0, 0, 32.1), [(1.3, 0), (1.2, 1.6), (0.05, 2.8)], white, 8)
    for i in range(8):
        a = i * math.pi / 4 + 0.39
        h.box(9.3 * math.cos(a), 9.3 * math.sin(a), 19, (0.6, 1.5, 2.8), DARK, a, **glass)
    g = H(b, -14, 3, 0.3)                                              # the tower with the bells
    g.box(0, 0, 0, (10, 10, 27), white, pattern=4)
    g.box(0, 0, 27, (11, 11, 0.9), white)
    for u in (-3.9, 3.9):
        for v in (-3.9, 3.9):
            g.box(u, v, 27.9, (2, 2, 9.5), white)
    g.box(0, 0, 37.4, (11, 11, 1.2), white)
    b.lathe(g(0, 0, 38.6), [(5.0, 0), (4.6, 2.0), (3.0, 4.0), (0.05, 5.0)], blue, 14, rough=0.3, coat=0.6, shade=1.0)
    b.ball(g(0, 0, 44.0), 0.7, SUN, 7, metal=1.0, rough=0.3)
    b.lathe(g(0, 0, 30.5), [(2.5, 0), (1.9, 0.8), (1.5, 3.0), (0.05, 4.0)], (0.70, 0.45, 0.14), 10, metal=1.0, rough=0.35)
    g.bar((0, -3.5, 34.6), (0, 3.5, 34.6), 0.35, WOOD, 5)
    window(g, 5.0, 0, 13, 2.8, 5.4, blue)
    ring(b, g(5.1, 0, 22.5), 1.5, 0.35, blue, None, (0, 1, 0), 14, 4)
    door(h, 11.0, 0, 0, blue, (0.60, 0.48, 0.34), 5.0, 9.0)
    a = np.linspace(0, math.pi, 9)
    tube(b, np.stack([4 + 3.0 * np.cos(a), 0 * a - 6.3, 9.4 + 2.6 * np.sin(a)], 1), 0.5, (0.60, 0.48, 0.34), 5)
    for v in (-8, 8):
        window(h, 11.0, v, 5.5, 3.0, 5.6, blue)
    for i in range(3):
        h.box(12.4 + 1.5 * i, 0, 0, (1.6, 9, 1.5 - 0.5 * i), (0.74, 0.68, 0.58))
    for x0, x1 in ((-31, -20), (17, 31)):                              # a low white wall with flowers over it
        b.box(((x0 + x1) / 2, -5.5, 0.3), (x1 - x0, 1.6, 4.0), white, pattern=4)
        for i in range(3):
            bush(b, x0 + (x1 - x0) * (i + 0.5) / 3, -5.8, 1.8, (0.12, 0.28, 0.05), (0.82, 0.12, 0.12), 1, 3.2, 8)
    for x, tall in ((22, 21), (27, 16)):                                # cypresses
        b.lathe((x, 4, 0.3), [(0.4, 0), (2.5, 3), (2.4, tall * 0.4), (1.3, tall * 0.8), (0.05, tall)], (0.05, 0.16, 0.05), 9, pattern=21, rough=0.9)
    person(b, 10, -10, 0.4, SUN, NAVY, 1, 0.5, size=1.25)
    person(b, -6, -11, -0.3, WHITE, RED, 0, 0.5, size=1.25, hat=STRAW)
    return b


def tower_hotel():
    """A high round hotel at the sea"""
    b, white = B(82), (0.86, 0.84, 0.79)
    patch(b, 0, 0, 33, 17, 0.4, (0.60, 0.50, 0.37), 30, 0.04, pattern=3)
    x0, y0, n = -5.0, 4.0, 9
    a = np.linspace(0, 2 * math.pi, 25)
    for i in range(n):
        z = 8.0 + 5.2 * i
        b.lathe((x0, y0, z), [(9.6, 0), (9.6, 4.6)], (0.05, 0.20, 0.27), 18, squash=0.85, rough=0.08, coat=1.0, shade=1.0)
        b.lathe((x0, y0, z + 4.4), [(9.6, 0), (11.6, 0), (11.6, 0.8), (9.6, 0.8)], white, 18, squash=0.85, smooth=False, shade=1.0)
        if i < n - 1:
            b.lathe((x0, y0, z + 6.3), [(11.5, 0), (11.5, 0.45)], (SUN if i % 2 else (0.05, 0.44, 0.46)), 18, squash=0.85, shade=1.0)
        for j in range(8):
            w = math.pi + (j + 0.5) * math.pi / 8
            b.box((x0 + 10.4 * math.cos(w), y0 + 8.9 * math.sin(w), z), (1.9, 0.4, 4.6), white, w)
    b.box((x0, y0 + 3, 0.4), (7, 13, 57), white, pattern=4)
    b.cylinder((x0, y0, 0.4), 13, 6.8, (0.05, 0.16, 0.20), 20, **glass)
    b.cylinder((x0, y0, 7.0), 14.5, 1.0, white, 24)
    for j in range(9):
        w = math.pi + j * math.pi / 8
        b.bar((x0 + 13.6 * math.cos(w), y0 + 13.6 * math.sin(w), 0.4), (x0 + 13.6 * math.cos(w), y0 + 13.6 * math.sin(w), 7.0), 0.5, white, 6)
    h = H(b, 17, 5, 0.4)
    h.box(0, 0, 0, (16, 20, 12), CORAL, pattern=4)
    h.box(0, 0, 12, (17, 21, 1.0), white)
    for v in (-6, 0, 6):
        window(h, 8.0, v, 2.6, 4.4, 7.0)
    awning(b, 17, -3.2, 11.4, 19, 4.2, SUN, WHITE, 1.2, 8)
    umbrella(b, 12, 3, 4.4, 7.5, BLUE, WHITE, 0.08, -1.57, 8, 13.3)
    umbrella(b, 21, 4, 4.4, 8.2, RED, WHITE, 0.08, -1.57, 8, 13.3)
    palm(b, -25, -1, 26, 11, 7, 2.8, 0.1, 11)
    bush(b, 28, -5, 2.6, LEAF, RED, 2)
    b.toy_car((6, -12, 0.4), 0.12, (0.70, 0.06, 0.04))
    person(b, -9, -13, 0.3, WHITE, BLUE, 1, 0.4, size=1.25)
    return b


def stage():
    """A stage for music under a big shell"""
    b = B(83)
    P.deck(b, (-24, 2, 3.6), (24, 2, 3.6), 24, DECK, 0.6)
    b.box((0, 2, 0), (47.5, 23.5, 3.1), (0.05, 0.34, 0.38), **planks)
    a = np.linspace(0, math.pi, 15)
    for i, (y, r) in enumerate(((-7.5, 25.0), (-2.0, 22.4), (3.5, 19.8), (9.0, 17.2))):   # four arches, the back ones smaller
        A = lambda R, yy: np.stack([R * np.cos(a), 0 * a + yy, 3.6 + R * 1.14 * np.sin(a)], 1)
        c, d = ((0.86, 0.38, 0.10), CREAM)[i % 2], np.array((0, 0, 0))
        sheet(b, np.stack([A(r, y), A(r - 1.0, y + 5.6)]), np.array(c) * 0.95, away=np.array((0, y, 300.0)), rough=0.7, shade=0.9)
        sheet(b, np.stack([A(r + 0.5, y), A(r - 0.5, y + 5.6)]), c, away=np.array((0, y, 0.0)), rough=0.7, shade=1.0)
        sheet(b, np.stack([A(r - 1.2, y - 0.1), A(r + 0.6, y - 0.1)]), WHITE, away=np.array((0, 99.0, 10)), rough=0.6, shade=1.0)
    a2 = np.linspace(0, math.pi, 13)
    sheet(b, np.stack([np.stack([k * 16.8 * np.cos(a2), 0 * a2 + 14, 3.6 + k * 19 * np.sin(a2)], 1) for k in (0.01, 1.0)]), (0.05, 0.28, 0.42), away=np.array((0, 99.0, 8)), shade=1.0, rough=0.8)
    for i in range(9):                                                  # a sun on the back wall
        w = math.pi * (i + 0.5) / 9
        d, s = np.array((math.cos(w), 0, math.sin(w))), np.array((-math.sin(w), 0, math.cos(w)))
        p = np.array((0, 13.7, 4.2))
        b.add([p + d * 6.8 - s * 0.9, p + d * 6.8 + s * 0.9, p + d * 12.5], np.tile((0, -1, 0), (3, 1)), [(0, 1, 2)], SUN, shade=1.0)
    sheet(b, np.stack([np.stack([k * 5.6 * np.cos(a2), 0 * a2 + 13.6, 4.2 + k * 5.6 * np.sin(a2)], 1) for k in (0.01, 1.0)]), SUN, away=np.array((0, 99.0, 8)), shade=1.0)
    for i, (x, c) in enumerate(((-3.4, RED), (0, WHITE), (3.4, RED))):  # drums
        b.cylinder((x, 5 + abs(x) * 0.3, 4.2), 1.8, 2.2, c, 10, **shiny)
    person(b, 0, 7.8, 0, WHITE, NAVY, 3, 4.2, size=1.3, arms=((1.5, -1.0, 4.4), (1.5, 1.0, 3.6)))
    for x, top, who in ((-9.5, SUN, 1), (9.5, TEAL, 0)):
        person(b, x, -1.5, -0.05 * x * 0.5, top, NAVY, who, 4.2, size=1.35, hat=STRAW if who else None, arms=((1.0, -0.4, 2.6), (1.0, 1.4, 3.2)))
        b.ball((x + 0.2, -3.0, 7.0), 1.0, (0.62, 0.30, 0.08), 8, squash=0.9, **shiny)
        b.bar((x, -3.0, 7.2), (x + 2.8, -2.8, 8.4), 0.2, DARK, 4)
    person(b, 0, -4.0, 0, CORAL, WHITE, 2, 4.2, size=1.35, arms=((1.3, -0.4, 4.2), (0.4, 1.8, 5.2)))
    b.bar((0.4, -6.2, 4.2), (0.2, -5.8, 9.4), 0.12, DARK, 4)
    for x in (-19, 19):
        for k in range(2):
            b.box((x, -3.5, 4.2 + 4.6 * k), (4.6, 3.8, 4.4), (0.04, 0.04, 0.045))
            b.bar((x, -5.5, 6.4 + 4.6 * k), (x, -5.42, 6.4 + 4.6 * k), 1.6, (0.16, 0.16, 0.17), 10)
            b.ball((x, -5.4, 6.4 + 4.6 * k), 0.9, (0.09, 0.09, 0.1), 7)
    for i, (x, y) in enumerate(((-15, -14), (-11.4, -15), (-6, -13.6), (5.5, -14.6), (9, -13.6), (15.5, -15))):
        person(b, x, y, math.pi + 0.02 * x, (RED, SUN, WHITE, TEAL, CORAL, BLUE)[i], (BLUE, NAVY, RED, WHITE, NAVY, SUN)[i], i, 0, size=1.25, arms=((0.6, -1.0, 5.6), (0.6, 1.0, 5.6)) if i % 2 else None)
    for i in range(2):
        b.box((0, -11.0 - 1.4 * i, 0), (9, 1.5, 2.2 - 1.1 * i), DECK)
    return b


def sails():
    """Small sailing boats with bright sails, ready on the sand"""
    b = B(84)
    for i, (x, y, tall, one, two, turn) in enumerate(((-26, 3, 31, RED, WHITE, 0.25), (-9, -4, 26, SUN, BLUE, 0.10), (8, 5, 36, (0.04, 0.42, 0.44), WHITE, 0.18), (25, -2, 29, (0.86, 0.36, 0.05), SUN, 0.32))):
        t = Builder(80, SKY, GROUND, 1)
        for f in (-1, 1):                                               # two hulls
            P.egg(t, (0, f * 3.6, 1.5), np.array((0, 1.0, 0)), np.array((0, 0, 1.15)), np.array((8.6, 0, 0.3)), WHITE if i % 2 else one, 9, 8, **shiny)
        t.box((-0.5, 0, 2.2), (6.4, 6.8, 0.3), DARK)
        for x_ in (-3.6, 2.6):
            t.bar((x_, -3.6, 2.3), (x_, 3.6, 2.3), 0.28, (0.6, 0.6, 0.6), 5)
        t.bar((2.4, 0, 2.3), (2.2, 0, tall), 0.28, (0.7, 0.7, 0.7), 6)
        t.bar((2.4, 0, 4.8), (-8.4, 0.4, 4.6), 0.2, (0.7, 0.7, 0.7), 5)
        T, S = np.meshgrid(np.linspace(0, 1, 10), np.linspace(0, 1, 5), indexing="ij")
        W = np.stack([2.1 - 10.4 * S * (1 - T ** 1.7) - 0.01, 1.2 * np.sin(math.pi * S) * (1 - 0.6 * T), 5.2 + (tall - 5.8) * T], 2)
        c = np.where((((T * 9).astype(int) + (S * 3).astype(int) * (i % 2)) % 3 == 0)[..., None], np.array(two), np.array(one))
        sheet(t, W, c, away=np.array((0, -40.0, 15)), sharp=True, rough=0.8, shade=1.0)
        sheet(t, W - (0, 0.05, 0), c, away=np.array((0, 40.0, 15)), sharp=True, rough=0.8, shade=1.0)
        W = np.array([[(2.5 + 5.4 * s * (1 - q), -0.8 * math.sin(math.pi * s), 3.6 + (tall * 0.72) * q) for s in (0, 0.5, 1)] for q in (0, 0.33, 0.66, 1)])
        sheet(t, W, WHITE, away=np.array((0, 40.0, 15)), rough=0.8, shade=1.0)
        sheet(t, W + (0, 0.05, 0), WHITE, away=np.array((0, -40.0, 15)), rough=0.8, shade=1.0)
        put(b, t, (x, y, 0.0), 1.0, turn)
        b.ball((x, y, 0), 5.0, SAND, 10, squash=0.10, **land)
    person(b, -17, -9, 0.4, CORAL, NAVY, 1, size=1.3, arms=((0.6, -1.2, 5.4), (0.3, 1.0, 2.4)))
    person(b, 1.5, -10, -0.2, (0.80, 0.50, 0.04), BLUE, 0, size=1.3)
    person(b, 16, -9.5, 0.2, WHITE, RED, 3, size=1.3, hat=WHITE)
    for i in range(4):
        b.ball((-34 + 1.8 * i, -8 + (i % 2), 0.9), 0.95, (RED, WHITE)[i % 2], 7, **shiny)
    tufts(b, ((-35, 6), (35, 5), (-1, 9)), 6)
    return b


def market():
    """Stalls with bright cloths, all sorts of things to buy"""
    b = B(85)
    for i, (x, y, one, two, high) in enumerate(((-26, 3, (0.05, 0.36, 0.42), WHITE, 13.5), (-9, 5, SUN, (0.80, 0.26, 0.06), 16.0), (9, 4, RED, WHITE, 14.0), (26, 3, BLUE, SUN, 15.0))):
        w = 14.0
        for dx in (-w / 2, w / 2):
            b.bar((x + dx, y + 5, 0), (x + dx, y + 5, high - 2.5), 0.32, WOOD, 5)
            b.bar((x + dx, y - 5, 0), (x + dx, y - 5, high - 2.5), 0.32, WOOD, 5)
        for k in range(6):                                              # a roof of cloth with a ridge
            x0, x1, c = x - w / 2 - 0.8 + k * (w + 1.6) / 6, x - w / 2 - 0.8 + (k + 1) * (w + 1.6) / 6, one if k % 2 else two
            cloth(b, [[(x0, y - 6.4, high - 3.2), (x1, y - 6.4, high - 3.2)], [(x0, y - 3, high - 1.0), (x1, y - 3, high - 1.0)], [(x0, y, high + 2.6), (x1, y, high + 2.6)]], c)
            cloth(b, [[(x0, y, high + 2.6), (x1, y, high + 2.6)], [(x0, y + 6.4, high - 3.2), (x1, y + 6.4, high - 3.2)]], c)
            b.add([(x0, y - 6.4, high - 3.2), (x1, y - 6.4, high - 3.2), ((x0 + x1) / 2, y - 6.5, high - 4.8)], np.tile((0, -1, 0.2), (3, 1)), [(0, 1, 2)], c, shade=1.0)
        b.box((x, y - 2.6, 0), (w - 1, 3.6, 4.0), DECK, **planks)
        b.quad([(x - 6.9, y - 4.6, 1.0), (x + 6.9, y - 4.6, 1.0), (x + 6.9, y - 4.5, 4.1), (x - 6.9, y - 4.5, 4.1)], np.array(one) * 0.9, rough=0.9)
        person(b, x + 2, y + 1.4, 0.1, (WHITE, TEAL, SUN, CORAL)[i], NAVY, i, 0.6, size=1.3, hat=STRAW if i % 2 else None, arms=((1.2, -0.8, 3.2), (1.2, 0.8, 3.2)))
        for k in range(5):
            px, c = x - 5.2 + 2.6 * k, (RED, SUN, TEAL, CORAL, WHITE)[(k + i) % 5]
            if i == 0:
                b.lathe((px, y - 2.8, 4.0), [(0.6, 0), (1.0, 0.8), (0.5, 1.9), (0.7, 2.4)], c, 7, **shiny)
            elif i == 1:
                b.lathe((px, y - 2.8, 4.0), [(1.25, 0), (1.25, 0.12), (0.7, 0.25), (0.6, 1.0), (0.01, 1.1)], STRAW if k % 2 else c, 8)
            elif i == 2:
                b.ball((px, y - 2.8, 4.8), 0.95, (0.86, 0.38, 0.03) if k % 2 else (0.14, 0.36, 0.05), 7, rough=0.4)
            else:
                b.box((px, y - 2.8, 4.0), (1.9, 2.4, 0.5 + 0.35 * (k % 3)), c, rough=0.9)
        for k in range(3):
            b.box((x - 4.2 + 4.2 * k, y - 5.0, high - 7.2), (2.0, 0.15, 3.2), (WHITE, RED, SUN, TEAL)[(k + i) % 4], rough=0.9) if i in (1, 3) else b.ball((x - 4.2 + 4.2 * k, y - 5.0, high - 5.6), 0.9, (1.5, 1.0, 0.5) if i == 0 else SUN, 7, squash=1.2, **(dict(pattern=255) if i == 0 else dict(rough=0.5)))
            b.bar((x - 4.2 + 4.2 * k, y - 5.0, high - 4.8), (x - 4.2 + 4.2 * k, y - 5.0, high - 2.6), 0.08, DARK, 3)
    for x, y, top, low, who, turn in ((-20, -9, CORAL, WHITE, 1, 2.8), (-5, -8, WHITE, BLUE, 0, 3.4), (3, -10, TEAL, NAVY, 3, 0.8), (20, -8, SUN, NAVY, 2, 3.3)):
        person(b, x, y, turn, top, low, who, size=1.3)
    crate(b, 17.4, -4, 0.2, (4, 3, 2.4), (0.62, 0.06, 0.03), 0, 6, 0.75)
    crate(b, 0, -3.4, 0.1, (4, 3, 2.4), (0.86, 0.66, 0.05), 0, 6, 0.75)
    return b


def mini_golf():
    """A small golf course with a windmill"""
    b = B(86)
    patch(b, 0, 0, 42, 18, 0.7, LAWN, 34, 0.06)
    for x, y, rx, ry, turn in ((-24, -3, 13, 5, 0.1), (4, -7, 14, 4.2, -0.1), (25, 0, 11, 5.5, 0.2)):   # three lanes with a white edge
        a = np.linspace(0, 2 * math.pi, 25)
        c, s = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.6, np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.6
        rim = lambda k, z: np.stack([x + k * (rx * c * math.cos(turn) - ry * s * math.sin(turn)), y + k * (rx * c * math.sin(turn) + ry * s * math.cos(turn)), 0 * a + z + 0.07 * (y + ry * s * k + 18)], 1)
        sheet(b, np.stack([rim(1.06, 0.2), rim(1.05, 1.2), rim(0.98, 1.2), rim(0.97, 0.7)]), WHITE, up=True, rough=0.5)
        sheet(b, np.stack([rim(0.001, 0.8), rim(0.98, 0.8)]), (0.04, 0.36, 0.16), up=True, rough=0.95, shade=1.0)
        gx = x + rx * 0.65
        flag(b, (gx, y, 1.5), 9.5, 4.2, 2.6, (RED, SUN, BLUE)[int(x > -10) + int(x > 10)], r=0.16)
    h = H(b, -3, 7, 0.5)                                                # the windmill
    b.lathe(h(0, 0, 0), [(5.6, 0), (4.0, 12.5)], WHITE, 10, pattern=33, id=3)
    b.lathe(h(0, 0, 12.5), [(4.9, 0), (0.05, 5.4)], RED, 10, rough=0.6, shade=1.0)
    h.box(5.0, 0, 0, (1.4, 3.0, 4.2), (0.05, 0.16, 0.40))
    h.box(5.75, 0, 0, (0.1, 2.0, 3.4), DARK)
    m = h(5.2, 0, 11.8)
    b.bar(h(3, 0, 11.8), m - (0, 0.4, 0), 0.7, (0.05, 0.16, 0.40), 7)
    for i in range(4):
        a = i * math.pi / 2 + 0.5
        d, s = np.array((math.cos(a), 0, math.sin(a))), np.array((-math.sin(a), 0, math.cos(a)))
        b.bar(m, m + d * 8.6, 0.22, WOOD, 4)
        q = [m + d * 1.8, m + d * 8.4, m + d * 8.4 + s * 2.2, m + d * 1.8 + s * 2.2]
        for y in (-0.1, 0.1):
            b.add([p + (0, y, 0) for p in q], np.tile((0, np.sign(y), 0.1), (4, 1)), [(0, 1, 2), (0, 2, 3)], SUN if i % 2 else (0.80, 0.26, 0.06), rough=0.8, shade=1.0)
    ring(b, (22, 0, 3.0), 3.2, 0.7, RED, WHITE, (1, 0.35, 0), 16, 6, **shiny)
    P.crag(b, (-33, 6, 0), 4.6, b.rng, (0.46, 0.36, 0.25), 0.9, 12)
    P.crag(b, (13, 8, 0), 3.4, b.rng, (0.46, 0.36, 0.25), 0.8, 12)
    person(b, -31, -4, -1.2, CORAL, NAVY, 1, 1.6, size=1.3, arms=((1.3, -0.2, 2.6), (1.3, 0.3, 2.8)))
    b.bar((-29.4, -4.5, 4.8), (-27.6, -5.2, 1.9), 0.13, (0.6, 0.6, 0.6), 4)
    b.ball((-26.6, -5.2, 2.2), 0.45, WHITE, 6)
    person(b, 8, -7, 0.8, WHITE, BLUE, 0, 1.6, size=1.3, hat=WHITE, arms=((0.6, -1.2, 5.6), (0.5, 1.0, 2.6)))
    person(b, 32, -8, 0.6, SUN, RED, 3, 0.7, size=0.95)
    for x, y, s, f in ((-15, 9, 3.2, RED), (28, 9, 3.4, SUN), (37, 4, 2.4, None), (-38, -2, 2.4, CORAL)):
        bush(b, x, y, s, np.array(LEAF) * b.rng.uniform(0.9, 1.3), f, 2)
    palm(b, 19, 10, 15, 9.5, 7, 0.4, 0.2, 11)
    return b


def look_out():
    """A high wooden tower to look out from, with a water tank beside it"""
    b = B(87)
    patch(b, 0, 0, 24, 15, 0.4, np.array(SAND) * 0.95, 24, 0.08)
    c = np.array((-5.0, 3.0))
    for f in (-1, 1):
        for g in (-1, 1):
            b.bar((c[0] + f * 8, c[1] + g * 7, 0), (c[0] + f * 4.6, c[1] + g * 4.6, 40), 0.75, OLD, 6, pattern=33, id=4)
    for i, z in enumerate((1, 11, 21, 31)):
        k0, k1 = 8 - 3.4 * z / 40, 8 - 3.4 * (z + 10) / 40
        for g in (-1, 1):
            y0, y1 = c[1] + g * (7 - 2.4 * z / 40), c[1] + g * (7 - 2.4 * (z + 10) / 40)
            for f in (-1, 1) if i % 2 else (1, -1):
                b.bar((c[0] - f * k0, y0, z), (c[0] + f * k1, y1, z + 10 if z < 31 else 40), 0.32, WOOD, 4)
            b.bar((c[0] - k1, y1, min(z + 10, 40)), (c[0] + k1, y1, min(z + 10, 40)), 0.45, WOOD, 4)
    for z in (20.6, 40):
        w = 14 if z > 30 else 13
        P.deck(b, (c[0] - w / 2, c[1], z + 0.7), (c[0] + w / 2, c[1], z + 0.7), w, np.array(DECK) * 1.15, 0.8)
        q = w / 2 - 0.4
        rail(b, [(c[0] - q, c[1] - q, z + 0.7), (c[0], c[1] - q, z + 0.7), (c[0] + q, c[1] - q, z + 0.7), (c[0] + q, c[1] + q, z + 0.7), (c[0] - q, c[1] + q, z + 0.7), (c[0] - q, c[1] - q, z + 0.7)], 3.2, (0.84, 0.66, 0.36), 0.25)
    for f in (-1, 1):
        for g in (-1, 1):
            b.bar((c[0] + f * 5.6, c[1] + g * 5.6, 40.7), (c[0] + f * 5.6, c[1] + g * 5.6, 49.5), 0.4, WOOD, 5)
    b.lathe((*c, 49.0), [(11.2, -0.6), (11.0, 0), (0.05, 7.6)], STRAW, 4, False, math.pi / 4, pattern=33, id=1, shade=1.0)
    person(b, c[0] - 2, c[1] - 4, 0.1, CORAL, NAVY, 0, 40.7, size=1.25, arms=((0.8, -1.4, 5.4), (0.8, 0.8, 3.6)))
    person(b, c[0] + 3, c[1] - 4, -0.2, SUN, BLUE, 1, 21.3, size=1.25)
    for f in (-1, 1):                                                   # ladders
        b.bar((c[0] + f * 1.3, c[1] - 9.5, 0), (c[0] + f * 1.3, c[1] - 6.4, 21), 0.28, (0.84, 0.66, 0.36), 4)
    for i in range(10):
        b.bar((c[0] - 1.3, c[1] - 9.3 + 0.29 * i, 1.4 + 2.0 * i), (c[0] + 1.3, c[1] - 9.3 + 0.29 * i, 1.4 + 2.0 * i), 0.2, (0.84, 0.66, 0.36), 4)
    for x, y in ((11, -1), (18, -1), (11, 6), (18, 6)):
        b.bar((x, y, 0), (x, y, 14), 0.5, OLD, 5, pattern=3)
    b.box((14.5, 2.5, 14), (9.5, 9.5, 0.7), DECK)
    b.lathe((14.5, 2.5, 14.7), [(4.4, 0), (4.4, 9.0)], (0.05, 0.34, 0.40), 14, **planks)
    b.lathe((14.5, 2.5, 23.7), [(5.0, 0), (0.05, 4.4)], (0.80, 0.30, 0.10), 14, rough=0.6, shade=1.0)
    for z in (16.5, 21):
        b.lathe((14.5, 2.5, z), [(4.5, 0), (4.5, 0.5)], (0.3, 0.3, 0.3), 14)
    person(b, 9, -9, math.pi, WHITE, RED, 3, 0.4, size=1.25)
    bush(b, -18, 2, 3.0, LEAF, RED, 2)
    bush(b, 20, -5, 2.2, LEAF, None, 2)
    tufts(b, ((-15, -7), (4, -9), (22, 3)), 5.5)
    return b

ROW2 = [("beach bar", beach_bar), ("lagoon with bridge", lagoon), ("lighthouse", light_tower), ("bungalows", bungalows), ("pool with slide", pool), ("big wheel", wheel), ("surf school", surf_school), ("palm grove", grove), ("harbour house", harbour), ("dune garden", garden), ("hotel", hotel), ("cliff and fall", cliff), ("bus and tent", camp), ("old houses", old_houses), ("promenade", promenade), ("boat yard", boat_yard), ("pirate playground", pirate), ("balloon", balloon), ("market", market), ("chapel", chapel), ("small sailing boats", sails), ("high round hotel", tower_hotel), ("mini golf", mini_golf), ("music stage", stage), ("look-out tower", look_out)]


def pieces(night=False):
    return [dict(name=name, ring=k, b=make(), lamps=[]) for k, row in enumerate((ROW0, ROW1, ROW2)) for name, make in row]
