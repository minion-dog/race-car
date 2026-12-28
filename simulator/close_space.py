"""What stands close around the board on the racing platform in orbit: tools and robots at the edge, then rovers, cargo and people at work, then a whole little moon town.

Every piece is a function that fills its own Builder and gives back its pools of light. Its front looks to -y. Plates, windows, cells, rock and crystals are those of place_space.py (pattern 43)"""
import math
from contextlib import contextmanager

import numpy as np

import place_space as P
from build3d import Builder
from place_space import BLINK, BLUE, CELLS, COOL, DARK, FOIL, GOLD, GREY, HULL, ORANGE, RED, ROCK, ROOMS, STEEL, STRIPES, TEAL, VENT, WARM, WHITE, crate, lamp, lattice, net, round_, upright

SKY, GROUND = (0.22, 0.29, 0.38), (0.09, 0.13, 0.19)                  # as in place_space.build
FRONT = -math.pi / 2                                                  # somebody who looks to the paper
AQUA, HONEY, DEEP, LEAF, SOIL, BLACK = (0.05, 0.60, 0.62), (0.90, 0.48, 0.05), (0.04, 0.26, 0.80), (0.10, 0.27, 0.04), (0.40, 0.31, 0.22), (0.02, 0.022, 0.027)
GLOW, CALM = (0.42, 0.30, 0.13), (0.10, 0.26, 0.32)                   # pools of light: warm, cool
SAND, NAVY, RUST, PINE = (0.36, 0.30, 0.235), (0.018, 0.075, 0.30), (0.80, 0.215, 0.022), (0.012, 0.235, 0.265)     # large calm areas of the houses in row 2
ALL = []


def piece(name, ring):
    return lambda f: ALL.append((name, ring, f)) or f


def V(*p):
    return np.array(p, float)


def pick(*colors):
    """A colour for every row of a net"""
    c = np.array(colors, float)
    return lambda i, j: c[np.minimum(i, len(c) - 1)]


def across(*colors):
    """A colour for every column of a net, again and again"""
    c = np.array(colors, float)
    return lambda i, j: c[j % len(c)]


# ---- small parts
@contextmanager
def plain(b):
    """Plates that are built inside have no seams: one calm painted area"""
    k = len(b.v)
    yield
    for a in b.v[k:]:
        on = (a["stuff"][:, 2] == 43) & (a["stuff"][:, 3] == HULL)
        a["stuff"][on, 2], a["pos"][on, 3], a["color"][on, 3] = 0, 0, 255


def outline(points, m):
    """m + 1 places along a line of corners (x, z); every corner is one of them"""
    p = np.array(points, float)
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    t = np.linspace(0, way[-1], m + 1)
    for w in way[1:-1]:
        t[np.argmin(np.abs(t - w))] = w
    return np.stack([np.interp(t, way, p[:, 0]), np.interp(t, way, p[:, 1])], 1)


def disc(b, at, way, r, color, n=10, **k):
    """A flat round lid that looks along way"""
    d = P.unit(way)
    u = P.unit(np.cross(d, (0, 0, 1.0) if abs(d[2]) < 0.9 else (1.0, 0, 0)))
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    E = np.asarray(at, float) + r * (np.outer(np.cos(a), u) + np.outer(np.sin(a), np.cross(d, u)))
    b.add(np.vstack([[at], E]), np.tile(d, (n + 1, 1)), [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)], color, **k)


def rod(b, p, q, r, color, n=8, ends=None, **k):
    """A bar with closed ends"""
    p, q = V(*p), V(*q)
    b.bar(p, q, r, color, n, **k)
    disc(b, p, p - q, r, color if ends is None else ends, n, **k)
    disc(b, q, q - p, r, color if ends is None else ends, n, **k)


def hoop(b, at, way, R, r, color, m=16, n=5, a0=0.0, a1=2 * math.pi, id=HULL, **k):
    """A ring (or a part of it) round the axis way"""
    d = P.unit(way)
    u = P.unit(np.cross(d, (0, 0, 1.0) if abs(d[2]) < 0.9 else (0, 1.0, 0)))
    v, t = np.cross(d, u), np.linspace(a0, a1, m + 1)
    round_(b, np.asarray(at, float) + R * (np.outer(np.cos(t), u) + np.outer(np.sin(t), v)), r, color, n, id, **k)


def wound(b, m, way, w, r, color, turns=5, n=12):
    """Cable on a drum: one body with ribs"""
    q = np.linspace(-0.5, 0.5, 2 * turns + 1)
    round_(b, [np.asarray(m, float) + np.asarray(way, float) * w * i for i in q], [r * (1.0 if k % 2 else 0.88) for k in range(len(q))], color, n, vary=0.1, rough=0.6)


def wheel(b, x, y, r, wide, hub=GOLD, turn=0.0):
    """It stands on the ground and rolls along x (turn = 0)"""
    a = V(-math.sin(turn), math.cos(turn), 0) * wide / 2
    m = V(x, y, r)
    rod(b, m - a, m + a, r, BLACK, 12, (0.05, 0.055, 0.06), rough=0.85)
    for f in (-1, 1):
        disc(b, m + a * f * 1.04, a * f, r * 0.62, hub, 8, rough=0.35, metal=0.5)
        disc(b, m + a * f * 1.08, a * f, r * 0.22, DARK, 6, rough=0.4)


def pad(b, w, d, h, color, cut=4.0, at=(0, 0, 0), edge=HULL, side=WHITE, cells=(6, 3), oval=False):
    """A finished deck plate with cut corners (or an oval one)"""
    at = V(*at)
    if oval:
        t = np.linspace(math.pi, 0, cells[0] + 1)
        x, y = np.cos(t) * w / 2, np.sin(t) * d / 2
    else:
        x = np.concatenate([[-w / 2], np.linspace(-w / 2 + cut, w / 2 - cut, cells[0] - 1), [w / 2]])
        y = np.minimum(d / 2, d / 2 - cut + w / 2 - np.abs(x))
    q = np.linspace(-1, 1, cells[1] + 1)
    net(b, np.stack([np.tile(x, (len(q), 1)), np.outer(q, y), np.full((len(q), len(x)), h)], 2) + at, color, rough=0.42, vary=0.12, shade=0.95)
    o = np.concatenate([np.stack([x, -y], 1), np.stack([x[::-1], y[::-1]], 1), [(x[0], -y[0])]])
    if oval:
        o = np.delete(o, len(x), 0)
    ring = lambda k, z: np.column_stack([o + np.sign(o) * k, np.full(len(o), z)]) + at
    net(b, [ring(0.35 * h ** 0.5, 0), ring(0, h)], GOLD if edge == STRIPES else side, edge, vary=0.0, rough=0.5, out=at, shade=0.8)


def patch(b, rx, ry, h, color, at=(0, 0, 0), kind="rock", n=22, seed=1):
    """Ground with an uneven edge: moon soil or lawn"""
    g, a = np.random.default_rng(seed), np.linspace(0, 2 * math.pi, n, endpoint=False)
    f = 1 + sum(g.uniform(0.02, 0.07) * np.sin(k * a + g.uniform(0, 6)) for k in (2, 3, 5, 7))
    f = f / f.max()
    R, Q = (0.0, 0.5, 0.86, 1.0), []
    for q, z in zip(R, (h, h * 0.97, h * 0.8, 0.0)):
        z = z * (1 + 0.25 * g.uniform(-1, 1, n) * (0 < q < 1))
        Q.append(np.stack([at[0] + rx * q * f * np.cos(a), at[1] + ry * q * f * np.sin(a), at[2] + z * np.ones(n)], 1))
    N = [np.stack([np.cos(a) * s, np.sin(a) * s, np.ones(n)], 1) for s in (0, 0.05, 0.35, 1.0)]
    I = [t for j in range(3) for i in range(n) for t in ((j * n + i, (j + 1) * n + i, (j + 1) * n + (i + 1) % n), (j * n + i, (j + 1) * n + (i + 1) % n, j * n + (i + 1) % n))]
    b.add(np.vstack(Q), np.vstack(N), I, color, rough=0.95, shade=0.95, **(dict(pattern=43, id=ROCK) if kind == "rock" else dict(pattern=21)))


def visor(b, at, way, r, wide=1.0, tall=0.8, n=8, rings=2, flat=0.0):
    """A golden pane that lies on a helmet of radius r: a cap with a clean rim. wide, tall = how far it reaches round (rad)"""
    d = P.unit(way)
    u = P.unit(np.cross(d, (0, 0, 1.0)))
    v, t = np.cross(u, d), np.linspace(0, 2 * math.pi, n, endpoint=False)
    D = [d[None]]
    for q in np.linspace(0, 1, rings + 1)[1:]:
        c, e = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.8 * wide * q, np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 0.8 * tall * q
        D.append(np.outer(np.cos(c) * np.cos(e), d) + np.outer(np.sin(c) * np.cos(e), u) + np.outer(np.sin(e), v))
    D = np.vstack(D)
    I = [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)] + [x for k in range(rings - 1) for i in range(n) for a, c in (((1 + k * n + i), (1 + k * n + (i + 1) % n)),) for x in ((a, a + n, c + n), (a, c + n, c))]
    b.add(np.asarray(at, float) + D * r, D, I, (0.60, 0.33, 0.03), rough=0.08, metal=0.8, coat=1.0, shade=1)


def rock(b, x, y, r, seed, n=10, form=(1, 1, 0.8), z=0.45, tone=1.0):
    P.stone(b, (x, y, r * form[2] * z), r, np.array(SOIL) * tone, n, seed, form)


def man(b, x, y, z=0.0, turn=FRONT, suit=ORANGE, h=6.2, pose="stand"):
    """Somebody in a space suit, made of few triangles. pose: stand, wave, work (both hands forward), carry, sit"""
    k, c, s = h / 9.0, math.cos(turn), math.sin(turn)
    low = 2.2 if pose == "sit" else 0.0
    at = lambda u, v, w: V(x + k * (c * u - s * v), y + k * (s * u + c * v), z + k * (w - low))
    K = dict(rough=0.65, shade=0.95)
    for f in (-1, 1):
        if pose == "sit":
            b.bar(at(0, 0.7 * f, 3.3), at(2.2, 0.8 * f, 3.2), 0.68 * k, WHITE, 5, **K)
            b.bar(at(2.2, 0.8 * f, 3.4), at(2.3, 0.8 * f, low + 0.3), 0.62 * k, suit, 5, **K)
        else:
            b.bar(at(0, 0.65 * f, 3.6), at(0.05, 0.85 * f, 0.9), 0.68 * k, WHITE, 5, **K)
            b.box(at(0.25, 0.85 * f, 0), (2.1 * k, 1.3 * k, 1.2 * k), suit, turn, **K)
        e = at(0.5, 2.2 * f, 5.0)
        hand = at(0.6, 2.9 * f, 8.6) if pose == "wave" and f > 0 else at(2.6, 1.0 * f, 5.0) if pose in ("work", "carry") else at(1.0, 2.0 * f, 3.4)
        b.bar(at(0, 1.2 * f, 6.2), e, 0.55 * k, WHITE, 5, **K)
        b.bar(e, hand, 0.5 * k, suit, 5, **K)
        b.ball(hand, 0.78 * k, WHITE, 5, **K)
    b.lathe(at(0, 0, 3.0), [(1.2 * k, 0), (1.55 * k, 1.3 * k), (1.45 * k, 2.9 * k), (0.7 * k, 3.7 * k)], WHITE, 7, **K)
    b.lathe(at(0, 0, 3.8), [(1.66 * k, 0), (1.66 * k, 0.7 * k)], suit, 7, **K)
    b.box(at(-1.6, 0, 3.6), (1.3 * k, 2.4 * k, 3.4 * k), GREY, turn, **K)
    b.ball(at(0, 0, 7.7), 1.5 * k, WHITE, 8, rough=0.3, coat=0.6, shade=1)
    visor(b, at(0, 0, 7.7), (c, s, 0.02), 1.62 * k, 1.15, 0.72)
    if pose == "carry":
        crate(b, at(3.2, 0, 4.4), (2.4 * k, 3.2 * k, 2.2 * k), GOLD, turn, 9, rough=0.5)


def tree(b, x, y, z, h, color=LEAF, kind="round", n=8):
    if kind == "fir":
        b.cylinder((x, y, z), h * 0.045, h * 0.25, (0.14, 0.085, 0.045), 5)
        for e in range(3):
            b.cone((x, y, z + h * (0.14 + 0.25 * e)), h * (0.27 - 0.06 * e), h * 0.40, np.array((0.035, 0.16, 0.05)) * (0.85 + 0.25 * e), 9, pattern=21, rough=0.9, shade=0.95)
        return
    b.cylinder((x, y, z), h * 0.05, h * 0.55, (0.14, 0.085, 0.045), 5)
    for e in range(3):
        b.ball(V(x, y, z + h * 0.70) + b.rng.normal(size=3) * h * (0.13, 0.11, 0.07), h * b.rng.uniform(0.21, 0.28), np.array(color) * b.rng.uniform(0.8, 1.3), n, bumps=0.2, pattern=21, rough=0.9, shade=0.95)


def bush(b, x, y, z, r, color=(0.13, 0.30, 0.04)):
    b.ball((x, y, z + r * 0.5), r, np.array(color) * b.rng.uniform(0.8, 1.25), 8, 0.8, 0.2, pattern=21, rough=0.9, shade=0.95)


def post(b, x, y, h, z=0.0, to=-1.0, light=WARM):
    """A lamp post that leans its lamp to the front"""
    b.cylinder((x, y, z), 0.8, 0.9, DARK, 6)
    b.bar((x, y, z), (x, y, z + h), 0.26, WHITE, 5, rough=0.35)
    b.bar((x, y, z + h), (x, y + 2.6 * to, z + h + 0.5), 0.22, WHITE, 4, rough=0.35)
    b.box((x, y + 2.6 * to, z + h), (1.4, 2.6, 0.6), DARK)
    b.box((x, y + 2.6 * to, z + h - 0.35), (1.1, 2.2, 0.35), light, pattern=255, bottom=True)


def blink(b, at, r=0.7):
    b.ball(at, r, (5, 0.6, 0.2), 6, pattern=43, id=BLINK)


def barrel(b, x0, x1, y, z, r, color, n=14, m=6, cap=TEAL, dome=0.45, ring=None, vary=0.08):
    """A module that lies along x: round ends in another colour, plates between"""
    l = r * dome
    x = np.concatenate([[x0, x0 + l * 0.12, x0 + l * 0.5, x0 + l], np.linspace(x0 + l, x1 - l, m + 1)[1:-1], [x1 - l, x1 - l * 0.5, x1 - l * 0.12, x1]])
    q = np.concatenate([[0.05, 0.5, 0.86, 1], np.ones(m - 1), [1, 0.86, 0.5, 0.05]]) * r
    k = len(x) - 2
    round_(b, [(i, y, z) for i in x], q, lambda i, j: np.where(((i < 3) | (i > k - 3))[..., None], np.array(cap), np.where(((j // 2 + i) % 7 == 0)[..., None], np.array(GREY) * 1.4 if ring is None else np.array(ring), np.array(color))), n, vary=vary, rough=0.4, shade=0.95)


def belt(b, x0, x1, y, z, r, a0, a1, color=DARK, id=ROOMS, m=4):
    """A strip on the front of a barrel, from angle a0 to a1 (0 = to the paper, up = positive): windows, stripes, cells"""
    x = np.linspace(x0, x1, m + 1)
    net(b, [np.stack([x, np.full(m + 1, y - r * math.cos(a)), np.full(m + 1, z + r * math.sin(a))], 1) for a in np.linspace(a0, a1, 3 if id != ROOMS else 2)], color, id, vary=0.3 if id == ROOMS else 0.05, rough=0.3, shade=0.95)


def door(b, x, y, z, w, h, paint=ORANGE, steps=2):
    """A lock with a lamp above, in front of a wall at y"""
    crate(b, (x, y - 0.6, z), (w * 1.45, 1.8, h * 1.16), paint, cell=h, rough=0.4)
    net(b, [[(x - w / 2, y - 1.56, z + i), (x, y - 1.56, z + i), (x + w / 2, y - 1.56, z + i)] for i in (0.2, h * 0.5, h)], GREY, HULL, rough=0.35, shade=0.9)
    b.box((x, y - 1.7, z + h * 1.02), (w * 0.8, 0.5, 0.45), WARM, pattern=255, bottom=True)
    for i in range(steps):
        b.box((x, y - 2.4 - 1.2 * i, 0), (w * 1.4, 1.4, max(z * (steps - i) / (steps + 1), 0.3)), STEEL, rough=0.5)


def cage(b, at, r, n=12, lat=(0, 26, 52, 74), thick=0.012, color=WHITE, sides=4):
    """The bars of a glass dome: triangles"""
    at, lat = V(*at), np.radians(lat)
    node = lambda i, j: at + r * V(math.cos(lat[i]) * math.cos((j + 0.5 * i) * 2 * math.pi / n), math.cos(lat[i]) * math.sin((j + 0.5 * i) * 2 * math.pi / n), math.sin(lat[i]))
    K = dict(rough=0.25, shade=1.0)
    for i in range(len(lat)):
        for j in range(n):
            b.bar(node(i, j), node(i, j + 1), r * thick, color, sides, **K)
            if i < len(lat) - 1:
                b.bar(node(i, j), node(i + 1, j), r * thick * 0.85, color, 3, **K)
                b.bar(node(i, j + 1), node(i + 1, j), r * thick * 0.85, color, 3, **K)
            elif j % 2 == 0:
                b.bar(node(i, j), at + (0, 0, r), r * thick * 0.85, color, 3, **K)
    lamp(b, at + (0, 0, r * 1.02), r * 0.04, WARM, 6)


def panel(b, at, w, h, lean, cells=(3, 2), color=BLUE, turn=0.0):
    """Solar cells that lean back, at = middle of their lower edge"""
    at, X, U = V(*at), V(math.cos(turn), math.sin(turn), 0), V(-math.sin(turn) * math.sin(lean), math.cos(turn) * math.sin(lean), math.cos(lean))
    G = lambda o: [[at + X * w * i + U * h * j + np.cross(X, U) * o for i in np.linspace(-0.5, 0.5, cells[0] + 1)] for j in np.linspace(0, 1, cells[1] + 1)]
    net(b, G(0), color, CELLS, vary=0.10, rough=0.2, shade=1.0)
    net(b, G(-0.35), WHITE, HULL, vary=0.05, rough=0.4)
    A = G(-0.15)
    for p, q in ((A[0][0], A[0][-1]), (A[-1][0], A[-1][-1]), (A[0][0], A[-1][0]), (A[0][-1], A[-1][-1])):
        b.bar(p, q, 0.28, WHITE, 4, rough=0.35, shade=1)


# ---- row 0: small things at the edge of the paper
@piece("tool box", 0)
def tool_box(b):
    crate(b, (0, 0, 0.3), (8, 4, 2.8), RED, 0, 4.2, rough=0.35)
    crate(b, (0, -0.02, 2.35), (8.2, 4.2, 0.45), WHITE, 0, 9)
    for x in (-3, 3):
        crate(b, (x, 0, 0), (1.2, 4.3, 0.4), DARK, 0, 9)
        b.box((x, -2.15, 1.7), (0.8, 0.35, 1.0), STEEL, metal=0.8, rough=0.3)
    crate(b, (0, 2.3, 3.0), (8, 0.7, 3.8), RED, 0, 4.2, axes=(V(1, 0, 0), P.unit((0, 1, -0.35)), P.unit((0, 0.35, 1))), rough=0.35)
    b.box((0, 0, 2.7), (7.4, 3.4, 0.18), BLACK)
    for x, c in ((-2.9, ORANGE), (-1.9, GOLD), (-0.9, BLUE)):
        b.bar((x, -1.2, 3.1), (x + 0.2, 0.3, 3.5), 0.33, c, 6, rough=0.3)
        b.bar((x + 0.2, 0.3, 3.5), (x + 0.45, 1.9, 4.0), 0.12, STEEL, 5, metal=1.0, rough=0.2)
    b.bar((0.6, -1.3, 3.0), (3.2, 0.9, 3.7), 0.25, STEEL, 5, metal=1.0, rough=0.25)
    hoop(b, (3.5, 1.15, 3.8), (0, -1, 0.3), 0.55, 0.2, STEEL, 8, 4, rough=0.25, metal=0.8)
    b.bar((-4.6, -3.4, 0.25), (-0.8, -4.1, 0.25), 0.25, STEEL, 5, metal=1.0, rough=0.25)     # a wrench in front of it
    for x, y in ((-4.9, -3.35), (-0.5, -4.15)):
        hoop(b, (x, y, 0.28), (0, 0, 1), 0.55, 0.24, STEEL, 8, 4, rough=0.25, metal=0.8)


@piece("beacon", 0)
def beacon(b):
    upright(b, (0, 0, 0), [(2.6, 0), (2.6, 0.7), (1.9, 1.0)], pick(DARK, GOLD), 10, rough=0.45)
    for k in range(3):
        a = k * 2.094 + 0.5
        b.bar((3.4 * math.cos(a), 3.4 * math.sin(a), 0.2), (0.4 * math.cos(a), 0.4 * math.sin(a), 3.6), 0.28, WHITE, 5, rough=0.35)
        b.cylinder((3.4 * math.cos(a), 3.4 * math.sin(a), 0), 0.7, 0.35, ORANGE, 7)
    t = np.linspace(0, 2 * math.pi, 11)
    net(b, [np.stack([1.1 * np.cos(t), 1.1 * np.sin(t), 0 * t + z], 1) for z in (0.9, 5.2)], GOLD, STRIPES, vary=0, rough=0.45, shade=0.95)
    upright(b, (0, 0, 5.2), [(1.5, 0), (1.5, 0.5), (1.0, 0.6)], DARK, 10)
    b.ball((0, 0, 6.6), 1.1, (5, 0.75, 0.16), 10, 1.1, pattern=43, id=BLINK)
    for k in range(4):
        a = k * math.pi / 2 + 0.4
        b.bar((1.3 * math.cos(a), 1.3 * math.sin(a), 5.6), (1.3 * math.cos(a), 1.3 * math.sin(a), 7.9), 0.12, STEEL, 4)
    upright(b, (0, 0, 7.8), [(1.5, 0), (1.3, 0.4), (0.1, 0.7)], ORANGE, 10, rough=0.35)
    return [(0, -2, 9, (0.35, 0.10, 0.04))]


@piece("young crystals", 0)
def young_crystals(b):
    patch(b, 5.2, 3.6, 0.7, SOIL, n=14, seed=3)
    rock(b, 1.0, 0.8, 2.0, 5, 12)
    P.cluster(b, (-0.8, 0.2, 0.3), 7.0, AQUA, 7)
    P.cluster(b, (2.9, -0.6, 0.3), 3.4, HONEY, 5)
    rock(b, -3.4, -1.2, 0.9, 6, 8)
    return [(0, -2, 10, CALM)]


@piece("small robot", 0)
def small_robot(b):
    for f in (-1, 1):                                                  # tracks
        round_(b, [(1.7 * f, y, z) for y, z in ((-2.2, 0.75), (-1.6, 1.4), (1.6, 1.4), (2.2, 0.75), (1.6, 0.4), (-1.6, 0.4), (-2.2, 0.75))], 0.45, BLACK, 4, rough=0.8)
        for y in (-1.4, 0, 1.4):
            rod(b, (1.3 * f, y, 0.85), (2.15 * f, y, 0.85), 0.5, STEEL, 7, GOLD, rough=0.4)
    crate(b, (0, 0, 1.2), (2.8, 3.2, 2.4), WHITE, 0, 9, rough=0.35)
    crate(b, (0, -1.6, 1.5), (2.0, 0.3, 1.0), ORANGE, 0, 9)
    b.cylinder((0, 0, 3.6), 0.5, 0.7, DARK, 7)
    crate(b, (0, -0.2, 4.2), (3.0, 2.2, 1.9), TEAL, 0, 9, rough=0.3)
    b.box((0, -1.32, 4.45), (2.5, 0.12, 1.3), BLACK, rough=0.1, coat=1.0)
    for f in (-1, 1):
        b.ball((0.62 * f, -1.42, 5.15), 0.36, COOL, 8, pattern=255)
        hoop(b, (1.6 * f, -0.2, 5.1), (1, 0, 0), 0.45, 0.16, ORANGE, 8, 4)
    b.bar((0.9, 0.3, 6.0), (1.1, 0.3, 7.6), 0.08, STEEL, 4)
    blink(b, (1.1, 0.3, 7.8), 0.3)
    b.bar((1.5, -0.3, 3.0), (2.9, -0.9, 3.9), 0.28, STEEL, 5)          # it waves
    b.bar((2.9, -0.9, 3.9), (3.2, -1.2, 5.6), 0.25, WHITE, 5)
    b.bar((-1.5, -0.3, 3.0), (-2.5, -1.2, 2.2), 0.28, STEEL, 5)
    b.bar((-2.5, -1.2, 2.2), (-2.3, -2.6, 2.5), 0.25, WHITE, 5)
    for p in ((3.2, -1.2, 5.6), (-2.3, -2.6, 2.5)):
        for f in (-1, 1):
            b.bar(p, V(*p) + (0.35 * f, -0.2, 0.7), 0.13, GOLD, 4)
    return [(0, -4, 7, CALM)]


@piece("gas bottles", 0)
def gas_bottles(b):
    b.box((0, 0, 0), (6.6, 3.2, 0.45), GREY, rough=0.5)
    for x, h, c in ((-1.9, 6.6, TEAL), (0.1, 7.6, ORANGE), (2.0, 5.8, WHITE)):
        upright(b, (x, 0.2, 0.45), [(0.9, 0), (0.95, 0.3), (0.95, h * 0.48), (0.95, h * 0.62), (0.95, h * 0.72), (0.5, h * 0.84), (0.3, h * 0.88)], pick(DARK, c, GOLD if c != GOLD else WHITE, c, WHITE, STEEL), 10, vary=0.03, rough=0.25)
        rod(b, (x - 0.45, 0.2, h * 0.93 + 0.4), (x + 0.45, 0.2, h * 0.93 + 0.4), 0.22, RED, 6)
        b.bar((x, 0.2, h * 0.85), (x, 0.2, h * 0.95 + 0.45), 0.2, STEEL, 5, metal=1.0, rough=0.3)
    for z in (1.6, 4.0):
        b.bar((-3.1, -0.9, z), (3.1, -0.9, z), 0.16, STEEL, 5, metal=1.0, rough=0.3)
    for x in (-3.1, 3.1):
        b.bar((x, -0.9, 0), (x, -0.9, 4.2), 0.18, STEEL, 5)
        b.bar((x, -0.9, 4.0), (x, 1.4, 4.0), 0.16, STEEL, 5)
        b.bar((x, 1.4, 0.3), (x, 1.4, 5.0), 0.18, STEEL, 5)
    t = np.linspace(0, 1, 9)
    round_(b, [(2.0 + 3.2 * math.sin(2.6 * i), 0.2 - 3.6 * i, max(0.35, 5.6 * (1 - 1.7 * i))) for i in t], 0.2, RED, 5)


@piece("moon rocks", 0)
def moon_rocks(b):
    rock(b, -1.2, 0.3, 3.1, 21, 16, (1.1, 0.8, 0.95))
    rock(b, 2.6, -0.6, 1.7, 22, 12, tone=1.2)
    rock(b, -4.3, -1.3, 1.0, 23, 8, tone=0.85)
    rock(b, 1.1, -2.5, 0.75, 24, 8, tone=1.1)
    b.bar((-0.6, 0.0, 2.6), (-0.6, 0.0, 6.4), 0.1, STEEL, 4)           # a sample flag, so one sees that somebody was there
    b.quad([(-0.6, 0, 6.3), (1.6, -0.3, 6.1), (1.6, -0.3, 4.9), (-0.6, 0, 5.0)], ORANGE, rough=0.7, shade=1)
    b.quad([(-0.6, -0.03, 5.85), (1.6, -0.33, 5.68), (1.6, -0.33, 5.32), (-0.6, -0.03, 5.45)], WHITE, rough=0.7, shade=1)


@piece("open hatch", 0)
def open_hatch(b):
    t = np.linspace(0, 2 * math.pi, 19)
    c = lambda r, z: np.stack([r * np.cos(t), r * np.sin(t), 0 * t + z], 1)
    net(b, [c(4.6, 0), c(4.4, 0.7)], GOLD, STRIPES, vary=0, rough=0.5, out=(0, 0, 0))
    net(b, [c(4.4, 0.7), c(3.3, 0.9)], WHITE, HULL, rough=0.4, shade=1)
    net(b, [c(3.3, 0.9), c(3.2, 0.05)], GREY, HULL, rough=0.4, shade=0.9)
    disc(b, (0, 0, 0.1), (0, 0, 1), 3.2, (1.2, 0.80, 0.34), 18, pattern=255)
    for x in (-0.8, 0.8):                                              # the ladder
        b.bar((x, -2.5, 0.1), (x, -3.2, 3.3), 0.17, ORANGE, 5)
    for z in (1.0, 1.9, 2.8):
        b.bar((-0.8, -2.52 - z * 0.2, z), (0.8, -2.52 - z * 0.2, z), 0.14, ORANGE, 4)
    d, m = P.unit((0, -0.92, 0.42)), V(0, 4.5, 3.9)                    # the lid stands open behind it
    rod(b, m - d * 0.35, m + d * 0.35, 3.5, TEAL, 18, WHITE, rough=0.35)
    hoop(b, m + d * 0.75, d, 1.4, 0.2, RED, 12, 4)
    for k in range(3):
        a = k * 2.094
        b.bar(m + d * 0.75, m + d * 0.75 + 1.4 * (math.cos(a) * V(1, 0, 0) + math.sin(a) * np.cross(d, (1, 0, 0))), 0.15, RED, 4)
    hoop(b, m + d * -0.4, d, 2.6, 0.22, GOLD, 14, 4)                   # ribs on its outer side
    for k in range(3):
        n = math.cos(k * 1.047) * V(1, 0, 0) + math.sin(k * 1.047) * np.cross(d, (1, 0, 0))
        b.bar(m - d * 0.4 - n * 2.6, m - d * 0.4 + n * 2.6, 0.2, WHITE, 4)
    for x in (-1.4, 1.4):
        b.box((x, 4.1, 0), (0.7, 1.4, 1.5), DARK)
    return [(0, -2, 8, GLOW)]


@piece("buggy wheel", 0)
def buggy_wheel(b):
    m, d = V(0, 0, 3.55), P.unit((0.12, -1, 0.26))
    for s in (-0.8, 0.8):
        hoop(b, m + d * s, d, 3.2, 0.34, (0.30, 0.31, 0.33), 18, 5, rough=0.3)
    u = P.unit(np.cross(d, (0, 0, 1)))
    v = np.cross(d, u)
    for k in range(18):                                                # the tread: plates across
        a = k * math.pi / 9
        n = math.cos(a) * u + math.sin(a) * v
        crate(b, m + n * 3.35, (2.1, 0.7, 0.28), GREY if k % 2 else GOLD, axes=(d, np.cross(n, d), n), cell=9, rough=0.4)
    for k in range(6):
        a = k * math.pi / 3
        n = math.cos(a) * u + math.sin(a) * v
        b.bar(m, m + n * 3.0 + d * 0.6, 0.17, GOLD, 4, metal=0.6, rough=0.3)
    rod(b, m - d * 0.9, m + d * 1.0, 0.95, WHITE, 10, ORANGE, rough=0.35)
    rock(b, 0.6, 2.1, 1.7, 31, 10)
    b.box((-3.0, -0.8, 0), (1.6, 1.4, 0.9), ORANGE, 0.3, taper=0.6)


@piece("helmet", 0)
def helmet(b):
    b.lathe((0, 0, 0), [(2.3, 0), (2.5, 0.35), (2.3, 0.8), (2.1, 1.0)], ORANGE, 16, rough=0.35)
    b.ball((0, 0, 3.4), 2.9, WHITE, 14, rough=0.3, coat=0.8)
    visor(b, (0, 0, 3.4), (0, -1, 0.05), 3.02, 1.15, 0.78, 20, 5)
    t = np.linspace(0, 2 * math.pi, 21)                                # the frame of the visor
    c, e = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.8 * 1.17, np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 0.8 * 0.80 + 0.05
    round_(b, [(3.0 * math.sin(i) * math.cos(k), -3.0 * math.cos(i) * math.cos(k), 3.4 + 3.0 * math.sin(k)) for i, k in zip(c, e)], 0.17, ORANGE, 4, vary=0)
    for f in (-1, 1):
        rod(b, (2.5 * f, 0.2, 3.4), (3.2 * f, 0.2, 3.4), 0.85, GREY, 8, TEAL, rough=0.4)
    lamp(b, (2.9, -0.5, 4.8), 0.4, WARM, 6)
    b.bar((2.8, 0.2, 4.1), (2.9, -0.2, 4.8), 0.25, DARK, 5)
    b.bar((4.6, -2.2, 0.45), (6.4, -0.9, 0.45), 0.5, WHITE, 7)         # a glove beside it
    b.ball((4.2, -2.5, 0.55), 0.75, ORANGE, 8, 0.7, rough=0.7)
    for k in range(3):
        b.bar((4.1, -2.5, 0.5), (3.2 + 0.4 * k, -3.3 - 0.15 * k, 0.35), 0.24, ORANGE, 5, rough=0.7)


@piece("cable reel", 0)
def cable_reel(b):
    for y in (-1.6, 1.6):
        hoop(b, (0, y, 3.0), (0, 1, 0), 2.6, 0.3, GOLD, 16, 5, rough=0.35)
        for k in range(4):
            a = k * math.pi / 2 + 0.6
            b.bar((0, y, 3.0), (2.6 * math.cos(a), y, 3.0 + 2.6 * math.sin(a)), 0.17, GOLD, 4)
        for f in (-1, 1):
            b.bar((0, y * 1.35, 3.0), (2.4 * f, y * 1.35, 0.15), 0.22, STEEL, 5)
    wound(b, (0, 0, 3.0), (0, 1, 0), 3.0, 2.05, ORANGE, 5)
    rod(b, (0, -2.4, 3.0), (0, 2.4, 3.0), 0.4, STEEL, 7, DARK)
    t = np.linspace(0, 1, 12)
    round_(b, [(1.75 + 4.2 * i, -1.2 - 1.6 * math.sin(4 * i), max(3.0 * (1 - 2.6 * i), 0.34)) for i in t], 0.32, ORANGE, 5, rough=0.6)
    rod(b, (5.9, -0.1, 0.45), (7.2, 0.4, 0.45), 0.45, DARK, 7, GOLD)


@piece("power box", 0)
def power_box(b):
    crate(b, (0, 0, 0.4), (6.4, 4.0, 4.4), GOLD, 0, 4.5, rough=0.4)
    for x in (-3.1, 3.1):
        for y in (-1.9, 1.9):
            b.bar((x, y, 0), (x, y, 5.3), 0.32, DARK, 6)
    for y in (-1.9, 1.9):
        b.bar((-3.1, y, 5.3), (3.1, y, 5.3), 0.32, DARK, 6)
    b.box((-1.3, -2.02, 2.4), (2.6, 0.16, 1.8), BLACK, rough=0.15)
    for k in range(4):                                                 # how full it is: three of four bars
        b.box((-2.25 + 0.63 * k, -2.12, 2.6), (0.42, 0.1, 0.5 + 0.3 * k), COOL if k < 3 else (0.10, 0.12, 0.13), pattern=255)
    net(b, [[(0.5, -2.05, z), (2.7, -2.05, z)] for z in (1.0, 4.2)], GREY, VENT)
    for x, c in ((-2.2, RED), (-1.2, BLUE)):
        rod(b, (x, -2.0, 1.3), (x, -2.5, 1.3), 0.35, c, 7)
    round_(b, [(-2.2, -2.5, 1.3), (-2.4, -3.4, 0.8), (-3.4, -4.0, 0.25), (-5.0, -3.6, 0.25), (-6.0, -2.4, 0.25), (-5.4, -1.2, 0.25)], 0.25, RED, 5)
    b.bar((0, 0, 4.8), (0, 0, 6.6), 0.13, STEEL, 4)
    lamp(b, (0, 0, 6.8), 0.4, WARM, 6)
    return [(-1, -4, 8, GLOW)]


@piece("seedling capsule", 0)
def seedling(b):
    upright(b, (0, 0, 0), [(2.9, 0), (2.9, 0.9), (2.5, 1.3), (2.5, 1.7)], pick(TEAL, WHITE, DARK), 14, rough=0.35)
    disc(b, (0, 0, 1.6), (0, 0, 1), 2.4, (0.07, 0.045, 0.03), 12, rough=0.95)
    b.bar((0, 0, 1.6), (0.15, 0, 4.9), 0.16, (0.12, 0.30, 0.04), 5)
    for k in range(8):                                                 # leaves in pairs
        a, z = k * 2.4, 2.5 + 0.38 * k
        d, n, l = V(math.cos(a), math.sin(a), 0), V(-math.sin(a), math.cos(a), 0), 1.75 - 0.1 * k
        p = V(0.05, 0, z)
        b.quad([p, p + d * l * 0.55 - n * 0.55 + (0, 0, 0.55), p + d * l + (0, 0, 0.45), p + d * l * 0.55 + n * 0.55 + (0, 0, 0.55)], np.array((0.13, 0.42, 0.05)) * (0.8 + 0.07 * k), pattern=21, rough=0.6, shade=1)
    b.ball((0.15, 0, 5.6), 0.62, (0.90, 0.50, 0.04), 8, rough=0.6, shade=1)
    for k in range(7):
        a = k * 2 * math.pi / 7
        b.ball((0.15 + 0.85 * math.cos(a), 0.85 * math.sin(a), 5.5), 0.42, WHITE, 6, 0.6, rough=0.6, shade=1)
    for k in range(6):
        a = k * math.pi / 3 + 0.3
        q = [V(r * math.cos(a), r * math.sin(a), z) for r, z in ((2.4, 1.7), (2.4, 5.2), (1.7, 6.8), (0, 7.5))]
        for p, e in zip(q, q[1:]):
            b.bar(p, e, 0.11, WHITE, 4, rough=0.2, shade=1)
    hoop(b, (0, 0, 5.2), (0, 0, 1), 2.4, 0.13, ORANGE, 12, 4)
    b.cylinder((0, 0, 7.3), 0.6, 0.5, ORANGE, 8)
    return [(0, -3, 7, CALM)]


@piece("drone", 0)
def drone(b):
    b.ball((0, 0, 2.6), 1.7, WHITE, 12, 0.62, rough=0.3, coat=0.7)
    b.ball((0, -1.25, 2.4), 0.65, BLACK, 8, rough=0.08, coat=1.0)
    lamp(b, (0, -1.82, 2.45), 0.2, COOL, 6)
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        d = V(math.cos(a), math.sin(a), 0)
        e = d * 4.1 + (0, 0, 3.1)
        b.bar(d * 1.2 + (0, 0, 2.8), e, 0.27, GREY, 5)
        b.cylinder(e - (0, 0, 0.5), 0.45, 1.1, ORANGE if k < 2 else TEAL, 7)
        hoop(b, e + (0, 0, 0.5), (0, 0, 1), 1.75, 0.13, ORANGE if k < 2 else TEAL, 12, 4)
        n = V(-d[1], d[0], 0)
        for f in (-1, 1):
            b.quad([e + (0, 0, 0.66) - d * 0.16, e + (0, 0, 0.66) + n * f * 1.6 - d * 0.1, e + (0, 0, 0.72) + n * f * 1.6 + d * 0.22, e + (0, 0, 0.72) + d * 0.16], BLACK, rough=0.4)
    for f in (-1, 1):
        b.bar((1.3 * f, 0, 2.0), (1.9 * f, 0, 0.15), 0.15, STEEL, 4)
        b.bar((1.9 * f, -1.8, 0.16), (1.9 * f, 1.8, 0.16), 0.16, STEEL, 5)
    crate(b, (0, 0.2, 0.7), (1.8, 1.8, 1.1), GOLD, 0, 9)


@piece("race camera", 0)
def race_camera(b):
    for k in range(3):
        a = k * 2.094 - 0.5
        b.bar((0.3 * math.cos(a), 0.3 * math.sin(a), 5.0), (2.7 * math.cos(a), 2.7 * math.sin(a), 0.1), 0.2, DARK, 5)
        b.cylinder((2.7 * math.cos(a), 2.7 * math.sin(a), 0), 0.4, 0.25, ORANGE, 6)
    b.cylinder((0, 0, 4.8), 0.6, 0.8, STEEL, 8)
    crate(b, (0, 0.4, 5.6), (2.2, 3.4, 2.1), WHITE, 0, 9, rough=0.35)
    rod(b, (0, -1.2, 6.6), (0, -2.7, 6.6), 0.8, DARK, 10, BLACK, rough=0.3)
    hoop(b, (0, -2.7, 6.6), (0, 1, 0), 0.8, 0.14, ORANGE, 10, 4)
    disc(b, (0, -2.72, 6.6), (0, -1, 0), 0.6, (0.02, 0.06, 0.12), 10, rough=0.05, coat=1.0)
    for y in (-0.3, 1.2):
        rod(b, (0.3, y, 8.2), (-0.3, y, 8.2), 0.75, GREY, 9, TEAL)
    lamp(b, (0.8, -1.35, 7.4), 0.2, (4.5, 0.4, 0.2), 6)


@piece("arrow board", 0)
def arrow_board(b):
    x = np.linspace(-5, 5, 5)
    q = np.stack([x, 0.04 * x * x - 0.4, 0 * x], 1)
    with plain(b):
        net(b, [q + (0, 0, 1.0), q + (0, 0, 4.6)], BLUE, vary=0, rough=0.3, shade=1)
    w = [V(i, 0.04 * i * i - 0.62, z) for i, z in ((3.2, 1.6), (3.2, 2.9), (-2.8, 2.9))]
    for p, e in zip(w, w[1:]):
        b.bar(p, e, 0.34, WHITE, 6, shade=1)
    for f in (-1, 1):
        b.bar(w[2], w[2] + (1.5, 0, 1.15 * f), 0.34, WHITE, 6, shade=1)
    net(b, [q + (0, 0.35, 1.0), q + (0, 0.35, 4.6)], WHITE, HULL)
    for z in (1.0, 4.6):
        for p, e in zip(q, q[1:]):
            b.bar(p + (0, 0.15, z), e + (0, 0.15, z), 0.3, ORANGE, 5, rough=0.35)
    for i in (0, 4):
        b.bar(q[i] + (0, 0.15, 0.2), q[i] + (0, 0.15, 5.4), 0.32, WHITE, 6)
        crate(b, q[i] + (0, 0.2, 0), (1.3, 2.8, 0.6), DARK, 0, 9)
        lamp(b, q[i] + (0, 0.15, 5.7), 0.42, WARM if i else COOL, 6)
    return [(0, -4, 9, GLOW)]


@piece("gold probe", 0)
def gold_probe(b):
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        b.bar((0.9 * math.cos(a), 0.9 * math.sin(a), 2.2), (2.6 * math.cos(a), 2.6 * math.sin(a), 0.2), 0.16, STEEL, 5)
        b.cylinder((2.6 * math.cos(a), 2.6 * math.sin(a), 0), 0.6, 0.25, WHITE, 7)
    crate(b, (0, 0, 1.7), (2.5, 2.5, 2.6), GOLD, 0, 1.4, id=FOIL, rough=0.25, metal=0.6, shade=1.0)
    for f in (-1, 1):
        b.bar((1.2 * f, 0, 3.2), (2.0 * f, 0, 3.2), 0.13, STEEL, 4)
        panel(b, (3.8 * f, -0.4, 1.9), 3.6, 2.7, 0.35, (2, 1))
    P.dish(b, (0, 0, 5.4), 1.7, (0.2, -1, 0.7), n=12, rings=2)
    b.bar((0, 0, 4.2), (0, 0, 5.4), 0.2, STEEL, 5)


# ---- row 1: people at work
def chassis(b, w, l, z, color):
    crate(b, (0, 0, z), (l, w, 1.6), color, 0, 6, rough=0.4)


@piece("big rover", 1)
def big_rover(b):
    for x in (-8, 0, 8):
        for y in (-5.2, 5.2):
            wheel(b, x, y, 2.5, 2.2, (WHITE, GOLD)[x == 0])
        b.bar((x, -4.2, 2.5), (x, 4.2, 2.5), 0.4, STEEL, 5)
    crate(b, (0, 0, 3.6), (21, 7.6, 1.5), DARK, 0, 7)
    prof = [(-10, 5.0), (10.4, 5.0), (11.2, 7.0), (8.6, 11.4), (-9.6, 11.4), (-10.6, 8.0), (-10, 5.0)]
    for y0, y1, c in ((-3.9, 3.9, WHITE),):                            # the cabin
        q = np.array(prof)
        net(b, [[(x, y0, z) for x, z in q], [(x, 0, z) for x, z in q], [(x, y1, z) for x, z in q]], across(ORANGE, GREY, BLACK, WHITE, ORANGE, ORANGE), HULL, smooth=False, rough=0.32, out=(0, 0, 8), shade=0.95)
        for y in (y0, y1):
            P_ = np.array([(x, y, z) for x, z in q[:-1]])
            b.add(P_, np.tile((0, y, 0), (6, 1)), [(0, i, i + 1) for i in range(1, 5)], c, rough=0.35, coat=0.5)
    net(b, [[(x, -4.0, z) for x in (-8.4, -4.2, 0)] for z in (7.6, 10.2)], DARK, ROOMS, vary=0.3, rough=0.2, shade=1)
    b.quad([(1.2, -4.0, 7.2), (9.3, -4.0, 7.2), (8.0, -4.0, 10.4), (1.2, -4.0, 10.4)], BLACK, rough=0.08, coat=1.0)
    net(b, [[(x, -4.02, z) for x in (-10, -4, 2, 10.4)] for z in (5.3, 6.5)], GOLD, STRIPES, vary=0, shade=0.9)
    for y in (-2.6, 2.6):
        lamp(b, (11.0, y, 6.0), 0.6, WARM, 6)
    crate(b, (-5.5, 0, 11.4), (7, 5, 1.4), TEAL, 0, 7, id=VENT)
    b.bar((3.5, 1, 11.4), (3.5, 1, 15.5), 0.35, STEEL, 5)
    P.dish(b, (3.5, 0.8, 16.5), 2.7, (0.3, -0.8, 0.7), n=14, rings=3)
    man(b, -15, -4.5, 0, -1.2, TEAL, pose="wave")
    man(b, 14.8, -5.5, 0, 2.9, GOLD, pose="carry")
    return [(13, -6, 14, GLOW)]


@piece("cargo stack", 1)
def cargo_stack(b):
    box = lambda x, y, z, c, t=0.0: crate(b, (x, y, z), (15, 7, 7), c, t, 5, side=VENT, rough=0.5)
    box(-8.5, 2, 0, TEAL)
    box(8, 2.4, 0, ORANGE, 0.05)
    box(-1.5, 2.6, 7, WHITE)
    box(1.5, 3, 14, BLUE, 0.03)
    for x, y, z in ((-8.5, -1.62, 0), (-1.5, -1.02, 7)):               # bands on them, not only colours
        net(b, [[(x - 7.4, y, z + i), (x + 7.4, y, z + i)] for i in (2.9, 4.3)], GOLD, STRIPES, vary=0, shade=0.95)
    crate(b, (-17.5, -5, 0), (4.2, 4.2, 3.6), GOLD, 0.3, 5, rough=0.5)
    crate(b, (-17.0, -5, 3.6), (3, 3, 2.6), RED, 0.7, 5, rough=0.5)
    crate(b, (14, -7, 0.9), (7, 4.5, 0.7), DARK, 0.1, 9)               # a cart with a load
    for x in (11.6, 16.4):
        for y in (-9, -5):
            wheel(b, x, y, 0.9, 0.8, WHITE)
    crate(b, (14.4, -7, 1.6), (4, 3.4, 3.2), TEAL, 0.1, 5, rough=0.5)
    b.bar((10.4, -7.4, 1.4), (8.4, -7.6, 4.2), 0.22, STEEL, 5)
    man(b, 6.9, -7.7, 0, 0.1, BLUE, pose="work")
    man(b, -10.5, -6.5, 0, -2.0, ORANGE)
    blink(b, (1.5, 3, 21.6), 0.7)
    return [(0, -7, 16, GLOW)]


@piece("robot arm", 1)
def robot_arm(b):
    pad(b, 32, 20, 0.6, GREY, 4, edge=STRIPES, cells=(6, 3))
    upright(b, (-7, 2, 0.6), [(4.4, 0), (4.4, 1.4), (3.0, 2.0), (2.6, 4.4), (2.9, 5.0)], pick(DARK, WHITE, ORANGE, WHITE), 14, rough=0.4)
    q = [V(-7, 2, 7), V(-9.5, 1, 17.5), V(3.6, -2, 19.5), V(7.4, -3, 15.2)]
    for p in q[:3]:
        rod(b, p - (0, 2.1, 0), p + (0, 2.1, 0), 1.9 if p[2] < 19 else 1.5, WHITE, 12, TEAL, rough=0.35)
    round_(b, [q[0], q[0] * 0.6 + q[1] * 0.4, q[1]], [1.7, 1.45, 1.25], ORANGE, 8, rough=0.35)
    round_(b, [q[1], q[1] * 0.8 + q[2] * 0.2, q[1] * 0.4 + q[2] * 0.6, q[2]], [1.3, 1.2, 0.95, 0.85], pick(ORANGE, ORANGE, DARK), 8, rough=0.35)
    b.bar(q[0] + (1.4, 0, 1), q[1] + (1.8, 0, -4), 0.4, STEEL, 6, metal=1, rough=0.2)
    b.bar(q[2], q[3], 0.8, WHITE, 8)
    b.box(q[3] - (0, 0, 1.4), (4.4, 2.4, 1.4), DARK)
    for f in (-1, 1):
        b.box(q[3] + (2.3 * f, 0, -4.2), (0.5, 2.2, 3.2), STEEL, metal=0.6, rough=0.3)
    crate(b, q[3] - (0, 0, 5.6), (4.1, 4.1, 3.8), GOLD, 0, 5, rough=0.45)
    crate(b, (8, -3, 0.6), (7, 6, 0.8), DARK, 0, 9)                    # where it puts them
    crate(b, (6.6, -2.4, 1.4), (4, 4, 3.6), TEAL, 0.05, 5)
    crate(b, (11, 2.6, 0.6), (5, 5, 4.4), WHITE, 0.2, 5)
    crate(b, (-13, -6.4, 0.6), (3.2, 2.2, 4.0), GREY, 0.2, 9)          # the desk of the one who steers it
    b.quad([(-14.6, -8.0, 4.7), (-11.6, -7.4, 4.7), (-11.9, -5.7, 5.7), (-14.9, -6.3, 5.7)], (0.3, 1.0, 1.2), pattern=255)
    man(b, -12.6, -3.3, 0.6, -1.4, TEAL, pose="work")
    return [(4, -5, 15, GLOW), (-12, -8, 8, CALM)]


@piece("listening post", 1)
def listening_post(b):
    pad(b, 22, 16, 0.6, GREY, 5, side=TEAL, cells=(5, 3))
    upright(b, (3, 1, 0.6), [(3.6, 0), (3.2, 3.6), (1.2, 4.6), (1.1, 9)], pick(WHITE, BLUE, WHITE), 12, rough=0.4)
    P.dish(b, (3, 1, 12.8), 7.6, (0.35, -0.8, 0.75), n=20, rings=4)
    crate(b, (-6.6, 1.5, 0.6), (5, 4.6, 6.4), WHITE, 0, 5, side=VENT)
    crate(b, (-6.6, 1.5, 7.0), (5.6, 5.2, 0.6), ORANGE, 0, 9)
    b.bar((-7.8, 2, 7.6), (-7.8, 2, 20.5), 0.25, STEEL, 5)
    for z, l in ((13, 3.2), (15.4, 2.5), (17.8, 1.8)):
        b.bar((-7.8 - l, 2, z), (-7.8 + l, 2, z), 0.14, WHITE, 4)
    blink(b, (-7.8, 2, 20.9), 0.6)
    man(b, -5.4, -5, 0.6, 1.2, ORANGE)
    return [(-5, -6, 12, CALM)]


@piece("round huts", 1)
def round_huts(b):
    patch(b, 21, 11.5, 0.5, SOIL, seed=8, n=24)
    for x, y, r, c in ((-7, 2, 9, TEAL), (9.6, 2.6, 6.8, ORANGE)):
        a = np.radians((0, 14, 32, 52, 72, 90))
        upright(b, (x, y, 0.3), [(r * 1.04, 0), (r * 1.04, 1.2)] + [(max(r * math.cos(i), 0.05), 1.2 + r * 0.92 * math.sin(i)) for i in a], lambda i, j, c=c: np.where(((j % 4 == 0) & (i > 0) | (i == 0))[..., None], np.array(c), np.array(WHITE)), 16, vary=0.06, rough=0.42, shade=0.95)
        lamp(b, (x, y, 1.7 + r * 0.92), 0.6, WARM, 6)
        for t in (-0.75, 0.75):
            d = V(math.sin(t) * 0.94, -math.cos(t) * 0.94, 0.34)
            disc(b, V(x, y, 1.5) + d * r * 1.02, d, r * 0.15, (2.2, 1.45, 0.6), 9, pattern=255)
            hoop(b, V(x, y, 1.5) + d * r * 1.02, d, r * 0.16, 0.25, DARK, 9, 4)
    round_(b, [(-7, -4, 3.6), (-7, -8, 3.6), (-7, -9.5, 3.6)], 3.3, pick(WHITE, ORANGE), 12, shade=0.95)
    disc(b, (-7, -9.3, 3.6), (0, -1, 0), 3.2, (0.10, 0.12, 0.15), 14, rough=0.4)
    hoop(b, (-7, -9.5, 3.6), (0, 1, 0), 3.2, 0.4, ORANGE, 14, 4)
    crate(b, (-7, -9.4, 0.7), (3.6, 0.5, 5.2), TEAL, 0, 9)
    b.box((-7, -9.7, 4.0), (2.0, 0.2, 1.1), (2.4, 1.6, 0.7), pattern=255)
    b.bar((-5.9, -9.9, 3.2), (-5.9, -9.9, 2.0), 0.16, WHITE, 5)
    crate(b, (-7, -10.6, 0.2), (4.6, 2.2, 0.6), STEEL, 0, 9)
    round_(b, [(0, 2.5, 3), (2, 2.5, 3), (4.5, 2.5, 3)], 2.4, WHITE, 10)
    man(b, 1.2, -6.5, 0.4, -1.3, GOLD, pose="wave")
    P.stone(b, (17, -5, 0.8), 1.8, SOIL, 10, 41)
    P.stone(b, (-17.6, -2, 0.7), 1.5, SOIL, 8, 42)
    return [(-7, -12, 10, GLOW)]


@piece("cable drums", 1)
def cable_drums(b):
    def drum(x, y, r, w, c, cable, turn):
        d = V(-math.sin(turn), math.cos(turn), 0)
        m = V(x, y, r)
        for f in (-1, 1):
            rod(b, m + d * f * w / 2, m + d * f * (w / 2 + 0.7), r, c, 16, c, rough=0.5)
            disc(b, m + d * f * (w / 2 + 0.75), d * f, r * 0.42, WHITE, 12, rough=0.5)
            disc(b, m + d * f * (w / 2 + 0.80), d * f, r * 0.16, BLACK, 8)
            for k in range(6):
                a = k * math.pi / 3
                o = math.cos(a) * V(d[1], -d[0], 0) + V(0, 0, math.sin(a))
                b.bar(m + d * f * (w / 2 + 0.8) + o * r * 0.45, m + d * f * (w / 2 + 0.8) + o * r * 0.95, 0.22, DARK, 3)
        wound(b, m, d, w, r * 0.80, cable, 6)
    drum(-8, 1, 6.6, 6, GOLD, BLACK, 0.0)
    drum(6.4, 2, 4.8, 5, TEAL, ORANGE, 0.35)
    drum(-1.2, -5.4, 2.6, 2.6, ORANGE, WHITE, -0.2)
    for k, (x, z) in enumerate(((13.5, 1.1), (15.9, 1.1), (14.7, 3.1))):    # pipes
        b.bar((x, -4, z), (x, 7, z), 1.1, (WHITE, STEEL, WHITE)[k], 10, rough=0.35)
        hoop(b, (x, -4, z), (0, 1, 0), 1.05, 0.2, ORANGE, 10, 4)
        disc(b, (x, -3.6, z), (0, -1, 0), 1.0, BLACK, 10)
    man(b, 4.6, -6.2, 0, -1.9, RED, pose="carry")
    return [(0, -8, 12, GLOW)]


@piece("star gazer", 1)
def star_gazer(b):
    pad(b, 21, 19, 0.6, GREY, oval=True, cells=(12, 3), side=BLUE)
    for k in range(3):
        a = k * 2.094 + 0.55
        b.bar((3.6 * math.cos(a) + 1, 3.6 * math.sin(a) + 1, 0.6), (1, 1, 9), 0.5, STEEL, 6)
    b.cylinder((1, 1, 8.4), 1.6, 1.8, DARK, 10)
    m, d = V(1, 1, 12), P.unit((0.62, -0.35, 0.62))
    round_(b, [m + d * s for s in (-7.0, -6.6, -4.4, -4.3, 1, 1.1, 6.6, 8.2, 8.3, 9)], [0.7, 1.1, 1.2, 1.8, 1.9, 2.2, 2.3, 2.3, 2.7, 2.7], pick(DARK, STEEL, GOLD, WHITE, GOLD, WHITE, TEAL, GOLD, DARK), 14, vary=0.04, rough=0.3)
    disc(b, m + d * 8.7, d, 2.5, (0.02, 0.07, 0.14), 14, rough=0.05, coat=1.0)
    b.bar(m + d * 0 + (0, 0, 2.6), m + d * 5 + (0, 0, 2.6), 0.5, ORANGE, 7)
    b.bar(m, m - (1.5, 3.4, 2.0), 0.4, STEEL, 6)
    b.ball(m - (1.5, 3.4, 2.0), 1.2, DARK, 8)
    man(b, -5.0, 3.6, 0.6, -0.55, BLUE, 6.4, "work")
    crate(b, (-5.2, 3.6, 0.6), (2.6, 2.6, 0.2), DARK, 0, 9)
    crate(b, (6.6, -4, 0.6), (3.4, 2.4, 2.8), WHITE, 0.3, 9)
    post(b, -7, -3.4, 8, 0.6, light=COOL)
    return [(-6, -6, 11, CALM)]


@piece("pod repair", 1)
def pod_repair(b):
    pad(b, 38, 21, 0.6, GREY, 5, edge=STRIPES, cells=(7, 3))
    for x in (-8, 7):                                                  # the lift
        crate(b, (x, 1, 0.6), (4, 9, 1.0), DARK, 0, 9)
        b.bar((x - 1.2, 1, 1.6), (x + 1.2, 1, 7), 0.55, STEEL, 6)
        b.bar((x + 1.2, 1, 1.6), (x - 1.2, 1, 7), 0.55, STEEL, 6)
        crate(b, (x, 1, 6.8), (5, 6, 0.7), GOLD, 0, 9)
    P.shuttle(b, (-0.5, 1, 10.2), (1, -0.12, 0), 12, RED, 0)
    for x in (-17, 17):                                                # a frame with lamps over it
        b.bar((x, 6, 0.6), (x, 6, 19), 0.55, ORANGE, 6)
    b.bar((-17, 6, 19), (17, 6, 19), 0.55, ORANGE, 6)
    for x in (-10, 0, 10):
        b.bar((x, 6, 19), (x, 3.0, 18.4), 0.25, STEEL, 4)
        b.box((x, 2.6, 18.0), (6, 1.4, 0.6), DARK)
        b.box((x, 2.6, 17.7), (5.6, 1.1, 0.3), WARM, pattern=255, bottom=True)
    man(b, 3, -6, 0.6, 1.9, ORANGE, pose="work")
    man(b, -12.5, -5.6, 0.6, -0.9, TEAL, pose="stand")
    crate(b, (11.5, -6.2, 1.2), (5, 3, 4), RED, -0.2, 4, rough=0.35)   # tools on wheels
    for x in (9.8, 13.2):
        wheel(b, x, -6.2, 0.7, 2.6, STEEL)
    return [(0, -4, 17, GLOW)]


@piece("oak in a tub", 1)
def oak_in_a_tub(b):
    pad(b, 27, 18, 0.6, GREY, 5, side=TEAL, cells=(6, 3))
    upright(b, (2, 2, 0.6), [(6.8, 0), (7.2, 2.6), (6.4, 3.0), (6.2, 2.5)], pick(WHITE, TEAL, WHITE), 16, rough=0.4)
    patch(b, 6.2, 6.2, 1.0, (0.08, 0.18, 0.03), (2, 2, 2.6), "grass", 14, 4)
    b.cylinder((2, 2, 3), 1.0, 8, (0.15, 0.09, 0.05), 7, r2=0.6)
    for x, y, z, r, c in ((0, 1, 13, 4.4, LEAF), (5, 2.6, 13.6, 4.0, (0.15, 0.33, 0.04)), (2.3, 3.4, 17.2, 3.9, (0.20, 0.34, 0.03)), (-2.4, 3, 15.2, 3.0, (0.08, 0.22, 0.04)), (3, -1, 15, 2.9, LEAF)):
        b.bar((2, 2, 9), (x, y, z - 1), 0.45, (0.15, 0.09, 0.05), 5)
        b.ball((x, y, z), r, c, 12, 0.85, 0.2, pattern=21, rough=0.9, shade=0.95)
    for k in range(8):
        a = k * 0.785
        b.ball((2 + 5 * math.cos(a), 2 + 5 * math.sin(a), 3.7), 0.55, (GOLD, RED, WHITE)[k % 3], 6, shade=1)
    crate(b, (-8.5, -1.5, 2.2), (8, 2.6, 0.5), ORANGE, 0.2, 9)          # a bench
    crate(b, (-8.7, -0.2, 3.2), (8, 0.5, 2.0), ORANGE, 0.2, 9)
    for x in (-11.5, -5.6):
        crate(b, (x, -1.5 + 0.2 * (x + 8.5), 0.6), (0.7, 2.4, 1.6), DARK, 0.2, 9)
    man(b, -9.6, -1.5, 2.55, FRONT + 0.2, BLUE, 6.2, "sit")
    man(b, -6.6, -0.9, 2.55, FRONT + 0.2, GOLD, 6.2, "sit")
    return [(-8, -5, 10, GLOW)]


@piece("sun cart", 1)
def sun_cart(b):
    crate(b, (0, 0, 2), (24, 7, 1.2), WHITE, 0, 6)
    for x in (-9.5, 9.5):
        for y in (-4, 4):
            wheel(b, x, y, 2.0, 1.5, ORANGE)
    crate(b, (-6, 0, 3.2), (7, 5, 3), TEAL, 0, 5, id=VENT)
    b.cylinder((2, 0, 3.2), 1.2, 6.2, STEEL, 9)
    for x in (-9, 0, 9):
        panel(b, (x + 2, -3.4, 7.2), 8.6, 11, 0.62, (2, 3))
    b.bar((-11.5, 0, 11.2), (15.5, 0, 11.2), 0.6, STEEL, 6)
    b.bar((12, 0, 2.6), (17.5, -2, 1.0), 0.35, DARK, 5)
    man(b, -14.6, -2.4, 0, -0.2, ORANGE, pose="work")
    return [(0, -7, 12, CALM)]


@piece("crystal dig", 1)
def crystal_dig(b):
    patch(b, 20, 11, 0.8, SOIL, seed=12, n=24)
    P.stone(b, (-5, 3, 2.6), 7.0, SOIL, 18, 61, (1.15, 0.8, 0.8))
    P.cluster(b, (-7, -1.4, 4.0), 11.5, DEEP, 7)
    P.cluster(b, (0.4, -2.6, 0.8), 6.0, AQUA, 6)
    crate(b, (12.5, 1.5, 2.6), (9.5, 5.6, 3.4), GOLD, 0.15, 5, rough=0.45)       # a cart with what they found
    for x in (9.4, 15.6):
        for y in (-1.6, 4.6):
            wheel(b, x, y + (x - 12.5) * 0.15, 1.5, 1.1, WHITE)
    for k, c in enumerate((AQUA, DEEP, HONEY, AQUA)):
        P.crystal(b, (9.6 + 2.0 * k, 1.2 + 0.3 * k, 5.4), 3.4, 0.7, (0.3 - 0.2 * k, -0.2, 1), c)
    man(b, 5.6, -5, 0.6, 2.7, ORANGE, pose="work")
    b.bar((2.2, -4.6, 1.2), (6.2, -5.4, 4.6), 0.28, STEEL, 5)
    man(b, -14, -4.4, 0.6, 0.4, TEAL, pose="stand")
    post(b, -17, 1, 11, 0.4)
    return [(-3, -6, 14, CALM), (-16, -3, 9, GLOW)]


@piece("moon buggy", 1)
def moon_buggy(b):
    for x in (-6.4, 6.4):
        for y in (-4.4, 4.4):
            m = V(x, y, 2.6)
            for s in (-0.6, 0.6):
                hoop(b, m + (0, s, 0), (0, 1, 0), 2.3, 0.32, GREY, 10, 4, rough=0.4)
            rod(b, m - (0, 0.8, 0), m + (0, 0.8, 0), 1.4, GOLD, 10, WHITE, rough=0.35)
        b.bar((x, -4, 2.6), (x, 4, 2.6), 0.35, STEEL, 5)
        for y in (-4.4, 4.4):
            hoop(b, (x, y, 2.6), (0, 1, 0), 3.1, 0.3, ORANGE, 5, 3, -2.6, -0.5)
    crate(b, (0, 0, 3.0), (17, 5.6, 0.8), WHITE, 0, 6)
    for y in (-1.5, 1.5):
        crate(b, (-1.2, y, 3.8), (2.8, 2.4, 0.8), BLUE, 0, 9)
        crate(b, (-2.8, y, 3.8), (0.7, 2.4, 3.8), BLUE, 0, 9)
    man(b, -1.0, -1.5, 4.6, 0, ORANGE, 6.0, "sit")
    man(b, -1.0, 1.5, 4.6, 0, TEAL, 6.0, "sit")
    crate(b, (4.6, 0, 3.8), (1.4, 5, 2.4), DARK, 0, 9)
    crate(b, (-6.2, 0, 3.8), (4, 5, 2.6), GOLD, 0, 3, id=FOIL, rough=0.25, metal=0.6)
    b.bar((7.4, 1.8, 3.8), (7.4, 1.8, 11), 0.2, STEEL, 5)
    P.dish(b, (7.4, 1.6, 12), 2.8, (0.5, -0.7, 0.8), GOLD, 14, 3)
    b.bar((-8, -2, 3.8), (-8.6, -2, 13), 0.13, STEEL, 4)
    b.quad([(-8.6, -2, 12.8), (-12.2, -2.4, 12.3), (-12.2, -2.4, 10.4), (-8.5, -2, 10.8)], ORANGE, rough=0.7, shade=1)
    b.quad([(-9.6, -2.12, 12.5), (-10.8, -2.27, 12.4), (-10.8, -2.27, 10.6), (-9.6, -2.12, 10.8)], WHITE, rough=0.7, shade=1)
    for y in (-2, 2):
        lamp(b, (8.6, y, 3.8), 0.55, WARM, 6)
    return [(13, -1, 11, GLOW)]


@piece("fuel wagon", 1)
def fuel_wagon(b):
    crate(b, (2, 0, 1.8), (25, 7, 1.2), DARK, 0, 6)
    for x in (-8, 6, 11):
        for y in (-3.8, 3.8):
            wheel(b, x, y, 2.0, 1.6, STEEL)
    barrel(b, -5, 15, 0, 7.2, 4.2, WHITE, 14, 4, ORANGE)
    belt(b, -3, 13, 0, 7.2, 4.27, -0.15, 0.35, GOLD, STRIPES, 5)
    for x in (0, 10):
        hoop(b, (x, 0, 7.2), (1, 0, 0), 4.3, 0.3, STEEL, 14, 4)
    crate(b, (-9.4, 0, 3), (6, 7, 5.2), ORANGE, 0, 6, rough=0.35)
    crate(b, (-9.0, 0, 8.2), (4.6, 6.2, 2.4), BLACK, 0, 9, id=HULL, rough=0.1, top=ORANGE)
    b.box((-9, 0, 10.6), (1.2, 3, 0.7), (5, 2.2, 0.3), pattern=255)
    b.cylinder((5, 0, 11.2), 1.3, 1.2, DARK, 9)
    b.bar((-2, 1, 11.6), (12, 1, 12.4), 0.18, STEEL, 4)
    round_(b, [(15, -1.5, 4.4), (17, -3.5, 3.8), (18, -5.5, 1.2), (15.5, -8, 0.4), (10, -8.6, 0.4), (6.5, -7.2, 1.6), (4.8, -6.6, 3.2)], 0.42, RED, 6)
    man(b, 3.0, -6.8, 0, 0.1, BLUE, pose="work")
    return [(-9, -6, 11, GLOW)]


@piece("snack capsule", 1)
def snack_capsule(b):
    pad(b, 27, 21, 0.5, GREY, 4, side=ORANGE, cells=(5, 3))
    upright(b, (0, 3, 0.5), [(6.6, 0), (6.8, 4.2), (6.8, 8.4), (6.4, 9.4), (4.2, 12.4), (0.1, 13.6)], pick(TEAL, WHITE, WHITE, TEAL, WHITE), 16, vary=0.05, rough=0.38)
    crate(b, (0, -2.6, 0.5), (10.4, 3.6, 9.6), TEAL, 0, 5, rough=0.4)
    b.quad([(-4.4, -4.45, 4.4), (4.4, -4.45, 4.4), (4.4, -4.45, 9.0), (-4.4, -4.45, 9.0)], (1.2, 0.78, 0.32), pattern=255)
    crate(b, (0, -5.9, 0.5), (10.4, 1.4, 3.5), WHITE, 0, 5, rough=0.4)
    b.box((0, -5.8, 4.0), (11, 2.2, 0.5), ORANGE, rough=0.4)
    man(b, -1.8, -4.9, 2.4, FRONT, RED, 6.0, "stand")                   # who sells
    for k, c in enumerate((ORANGE, GOLD, TEAL)):
        b.cylinder((1.2 + 1.2 * k, -5.8, 4.5), 0.42, 1.2, c, 7)
    x = np.linspace(-5.6, 5.6, 9)                                      # the roof over the counter: broad stripes
    net(b, [np.stack([x, 0 * x - 4.3, 0 * x + 10.6], 1), np.stack([x, 0 * x - 8.0, 0 * x + 9.4], 1), np.stack([x, 0 * x - 8.2, 0 * x + 8.5], 1)], across(RED, WHITE), HULL, vary=0, rough=0.6, shade=1)
    hoop(b, (0, 3, 16.6), (0.3, -1, 0), 2.4, 0.75, HONEY, 14, 7, rough=0.5)  # its sign is a ring cake
    b.cylinder((0, 3, 13.8), 0.35, 1.2, STEEL, 6)
    for x, y in ((9.2, -4.6), (-9.4, -4.4)):                           # tables
        b.cylinder((x, y, 0.5), 0.4, 3.0, STEEL, 6)
        b.cylinder((x, y, 3.4), 2.2, 0.35, GOLD, 12)
    man(b, 9.8, -1.0, 0.5, FRONT, GOLD)
    man(b, 5.0, -9.2, 0.5, 2.2, BLUE, pose="wave")
    return [(0, -7, 14, (0.5, 0.34, 0.14))]


@piece("start lights", 1)
def start_lights(b):
    pad(b, 25, 15, 0.6, GREY, 4, edge=STRIPES, cells=(6, 2))
    for x in (-9, 9):
        lattice(b, (x, 1, 0.6), (x, 1, 17), 2.2, 0.22, WHITE, 2.7)
    crate(b, (0, 1, 15.6), (24, 2.6, 6.4), DARK, 0, 6, rough=0.35)
    net(b, [np.stack([np.linspace(-11.4, 11.4, 20), np.full(20, -0.5), np.full(20, z)], 1) for z in (15.9, 17.1, 18.3)], lambda i, j: np.where(((i + j) % 2 == 0)[..., None], np.array(WHITE), np.array(BLACK)), HULL, vary=0, rough=0.5, shade=1)
    for k in range(5):
        x = -8.4 + 4.2 * k
        disc(b, (x, -0.42, 20), (0, -1, 0), 1.35, (3.6, 0.25, 0.08) if k < 3 else (0.05, 0.05, 0.05), 10, pattern=255)
        hoop(b, (x, -0.5, 20), (0, -1, 0), 1.45, 0.24, WHITE, 10, 4)
    crate(b, (0, 1.5, 0.6), (7, 4, 4.6), WHITE, 0, 5, side=ROOMS)
    man(b, -4.6, -3, 0.6, FRONT, GOLD, pose="wave")
    man(b, 5.4, -3.4, 0.6, -1.0, RED)
    return [(0, -4, 15, (0.42, 0.18, 0.07))]


@piece("salad tunnel", 1)
def salad_tunnel(b):
    pad(b, 37, 20, 0.6, WHITE, 4, side=TEAL, cells=(7, 3))
    for x in np.linspace(-15, 15, 6):
        hoop(b, (x, 0.5, 0.6), (1, 0, 0), 8.0, 0.32, WHITE, 10, 4, math.pi, 2 * math.pi)
    for a in np.linspace(0.28, math.pi - 0.28, 5):
        b.bar((-15, 0.5 - 8 * math.cos(a), 0.6 + 8 * math.sin(a)), (15, 0.5 - 8 * math.cos(a), 0.6 + 8 * math.sin(a)), 0.18, WHITE, 4, shade=1)
    for r, y in enumerate((-4.2, 0.4, 5)):
        z = 2.0 + 1.2 * r
        crate(b, (0, y, 0.6), (28, 2.8, z - 0.6), ORANGE if r != 1 else GREY, 0, 9)
        for k in range(8):
            x, c = -12.2 + 3.5 * k + 0.3 * r, ((0.13, 0.42, 0.05), (0.30, 0.45, 0.04), (0.38, 0.05, 0.05))[(k // 2 + r) % 3]
            b.ball((x, y, z + 0.7), 1.45, np.array(c) * b.rng.uniform(0.8, 1.2), 6, 0.75, 0.25, pattern=21, rough=0.8, shade=0.95)
    b.box((0, 0.5, 8.1), (30, 0.8, 0.35), (3.0, 2.3, 1.4), pattern=255, bottom=True)
    man(b, 16.6, -5, 0.6, 2.4, TEAL, pose="carry")
    return [(0, -7, 16, GLOW)]


@piece("fan stand", 1)
def fan_stand(b):
    for k in range(3):
        crate(b, (0, 3.2 * k - 2, 0), (30, 3.2, 2.4 + 2.6 * k), (GREY, TEAL, GREY)[k], 0, 7.5, top=WHITE, rough=0.45)
    net(b, [[(x, -3.62, z) for x in np.linspace(-15, 15, 5)] for z in (0.3, 1.8)], GOLD, STRIPES, vary=0, shade=0.9)
    for x, k, c, p in ((-11, 0, ORANGE, "wave"), (-3.4, 0, BLUE, "sit"), (6, 0, GOLD, "wave"), (-7, 1, TEAL, "sit"), (2, 1, RED, "wave"), (10.6, 1, WHITE, "sit"), (-12, 2, GOLD, "sit")):
        z = 2.4 + 2.6 * k
        man(b, x, 3.2 * k - 2 + (0.3 if p != "sit" else -0.7), z - (0.5 if p == "sit" else 0), FRONT, c, 5.8, p)
    for x in (-14.6, 14.6):
        b.bar((x, 5.6, 0), (x, 5.6, 19), 0.35, STEEL, 5)
        b.quad([(x, 5.5, 18.8), (x + 5 * (-1 if x > 0 else 1), 5.1, 18.0), (x + 5 * (-1 if x > 0 else 1), 5.1, 14.8), (x, 5.5, 15.4)], ORANGE if x > 0 else TEAL, rough=0.7, shade=1)
        b.quad([(x, 5.44, 17.7), (x + 5 * (-1 if x > 0 else 1), 5.04, 17.0), (x + 5 * (-1 if x > 0 else 1), 5.04, 15.9), (x, 5.44, 16.5)], WHITE, rough=0.7, shade=1)
    return [(0, -7, 15, GLOW)]


@piece("gold lander", 1)
def gold_lander(b):
    patch(b, 14.5, 12, 0.6, SOIL, seed=91, n=22)
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        d = V(math.cos(a), math.sin(a), 0)
        upright(b, d * 10.4 + (0, 0, 0.4), [(1.9, 0), (1.5, 0.6), (0.4, 0.9)], WHITE, 9)
        b.bar(d * 10.4 + (0, 0, 1), d * 5.2 + (0, 0, 8.4), 0.5, STEEL, 6)
        for t in (-0.45, 0.45):
            b.bar(d * 8.6 + (0, 0, 3.4), V(4.9 * math.cos(a + t), 4.9 * math.sin(a + t), 4.6), 0.26, STEEL, 4)
    a8 = dict(turn=math.pi / 8)
    upright(b, (0, 0, 4.2), [(5.0, 0), (5.8, 0.7), (5.8, 4.2), (5.0, 4.9)], GOLD, 8, id=FOIL, smooth=False, rough=0.25, metal=0.6, shade=1, **a8)
    upright(b, (0, 0, 1.6), [(2.2, 0), (1.0, 2.7)], DARK, 10)
    upright(b, (0, 0, 9.1), [(4.6, 0), (4.9, 1.2), (4.9, 4.4), (3.2, 7.2), (1.6, 7.6)], pick(GREY, WHITE, WHITE, ORANGE), 8, smooth=False, rough=0.4, shade=1, **a8)
    for x in (-1.5, 1.5):
        b.quad([(x - 0.9, -4.62, 11.6), (x + 0.9, -4.62, 11.6), (x + 0.7, -4.62, 13.2), (x - 0.7, -4.62, 13.2)], (1.9, 1.3, 0.55), pattern=255)
    for z in np.linspace(1.2, 9, 7):                                   # the ladder
        b.bar((-0.9, -5.4 - (9 - z) * 0.35, z), (0.9, -5.4 - (9 - z) * 0.35, z), 0.16, ORANGE, 4)
    for x in (-0.9, 0.9):
        b.bar((x, -8.3, 0.6), (x, -5.4, 9), 0.2, ORANGE, 5)
    P.dish(b, (2.6, -0.5, 18.4), 2.2, (0.4, -0.8, 0.6), GOLD, 12, 2)
    b.bar((1.4, 0, 15.6), (2.6, -0.4, 18), 0.25, STEEL, 5)
    man(b, -6.5, -8.6, 0.5, -1.1, BLUE, pose="wave")
    return [(0, -8, 13, GLOW)]


@piece("lifting robot", 1)
def lifting_robot(b):
    for f in (-1, 1):                                                  # a walking machine that somebody drives, it carries a container
        q = [V(3.6 * f, 1, 11), V(5.2 * f, 3.4, 6.4), V(4.6 * f, 0.6, 1.8)]
        round_(b, [q[0], (q[0] + q[1]) / 2, q[1]], [1.5, 1.3, 1.1], ORANGE, 8)
        round_(b, [q[1], (q[1] + q[2]) / 2, q[2]], [1.1, 1.4, 1.0], WHITE, 8)
        rod(b, q[1] - (1.3, 0, 0), q[1] + (1.3, 0, 0), 1.4, DARK, 9, GOLD)
        crate(b, (4.6 * f, -0.4, 0), (4.2, 7, 1.6), DARK, 0, 9)
        net(b, [[(4.6 * f + i, -3.95, z) for i in (-2.1, 2.1)] for z in (0.1, 1.5)], GOLD, STRIPES, vary=0)
        s_ = V(5.6 * f, 0.6, 16.4)
        b.ball(s_, 1.9, WHITE, 10, rough=0.35)
        b.bar(s_, V(8.4 * f, -2.4, 12.4), 1.0, ORANGE, 8)
        b.bar(V(8.4 * f, -2.4, 12.4), V(7.2 * f, -6.6, 9.4), 0.85, WHITE, 8)
        crate(b, (7.0 * f, -7, 7.2), (1.0, 3.4, 4.4), DARK, 0, 9)
    crate(b, (0, 1.4, 9.6), (7.4, 5.6, 2.4), DARK, 0, 5)
    crate(b, (0, 1.6, 12), (8.4, 6, 7.2), ORANGE, 0, 5, rough=0.35)
    b.box((0, -1.5, 13.2), (5.8, 0.5, 4.8), BLACK, rough=0.1, coat=1)
    man(b, 0, -2.0, 12.6, FRONT, TEAL, 5.6, "work")
    for x in (-3.2, 3.2):
        lamp(b, (x, -1.7, 19), 0.6, WARM, 6)
    for x in (-3, 3):
        b.bar((x, -4.4, 12.8), (x, -4.4, 18.6), 0.28, STEEL, 5)
    b.bar((-3, -4.4, 18.6), (3, -4.4, 18.6), 0.28, STEEL, 5)
    crate(b, (0, -7.4, 6.6), (13, 6, 5.4), TEAL, 0, 4.4, side=VENT)
    man(b, 13, -7, 0, 2.5, GOLD, pose="wave")
    blink(b, (0, 2, 20), 0.8)
    return [(0, -10, 13, GLOW)]


@piece("model of the planets", 1)
def planets(b):
    pad(b, 25, 24, 0.6, GREY, oval=True, cells=(14, 3), side=GOLD)
    upright(b, (0, 0, 0.6), [(4.6, 0), (4.2, 1.6), (1.4, 2.4), (0.8, 7.4)], pick(BLUE, WHITE, GOLD), 14, rough=0.35)
    b.ball((0, 0, 11), 3.7, (1.7, 0.80, 0.14), 16, pattern=255)
    for R, a, tilt, q, c in ((6.6, 3.9, 0.10, 1.1, RED), (9.0, 5.7, -0.12, 1.6, TEAL), (11.6, 4.35, 0.07, 1.3, BLUE), (11.6, 0.5, 0.07, 2.1, HONEY)):
        w = P.unit((tilt, tilt * 0.6, 1))
        if a != 0.5:
            hoop(b, (0, 0, 11), w, R, 0.16, GOLD, 28, 3, vary=0, rough=0.3)
        u = P.unit((math.cos(a), math.sin(a), -(math.cos(a) * w[0] + math.sin(a) * w[1]) / w[2]))
        p = V(0, 0, 11) + u * R
        b.ball(p, q, c, 10, rough=0.35, coat=0.6)
        if q > 2:
            hoop(b, p, (0.3, -0.2, 1), q * 1.6, 0.28, WHITE, 14, 3, vary=0)
    for k in range(3):
        a = k * 2.094 + 1.57
        b.bar((0, 0, 8), (6.6 * math.cos(a), 6.6 * math.sin(a), 11 - 0.6 * math.cos(a)), 0.15, GOLD, 4)
    man(b, -7.0, -8.6, 0.6, 1.1, ORANGE)
    man(b, 5.2, -9.4, 0.6, 2.0, RED, 4.4, "wave")
    return [(0, 0, 15, (0.55, 0.36, 0.13))]


@piece("winners", 1)
def winners(b):
    pad(b, 31, 17, 0.6, GREY, 4, side=GOLD, cells=(6, 2))
    for x, h, c, m, p in ((-7.2, 3.6, TEAL, BLUE, "wave"), (0, 5.6, GOLD, ORANGE, "wave"), (7.2, 2.4, ORANGE, RED, "stand")):
        crate(b, (x, 0, 0.6), (6.8, 6, h), c, 0, 7, top=WHITE, rough=0.35)
        man(b, x, 0, 0.6 + h, FRONT, m, 6.2, p)
    for x, n in ((-7.2, 2), (0, 1), (7.2, 3)):                         # one, two, three bars tell the place
        for k in range(n):
            b.box((x + 1.0 * (k - (n - 1) / 2), -3.1, 1.2), (0.5, 0.2, 1.5), WHITE, shade=1)
    upright(b, (12.6, -4.6, 0.6), [(1.2, 0), (1.0, 2.4), (0.4, 2.8), (0.4, 3.6), (1.5, 5), (1.7, 7)], pick(DARK, STEEL, GOLD, GOLD, GOLD), 12, rough=0.2, metal=0.7, shade=1)
    for x in (-13, 13):
        b.bar((x, 4.6, 0.6), (x, 4.6, 19), 0.35, STEEL, 6)
    b.bar((-13, 4.6, 19), (13, 4.6, 19), 0.35, STEEL, 6)
    net(b, [np.stack([np.linspace(-12.6, 12.6, 15), np.full(15, 4.5), np.full(15, z)], 1) for z in (14.6, 16.5, 18.4)], lambda i, j: np.where(((i + j) % 2 == 0)[..., None], np.array(WHITE), np.array(BLACK)), HULL, vary=0, rough=0.7, shade=1)
    man(b, -11.8, -5.4, 0.6, 0.6, TEAL, pose="wave")
    return [(0, -6, 15, (0.5, 0.34, 0.14))]


@piece("satellite on its stand", 1)
def satellite_stand(b):
    pad(b, 42, 19, 0.6, GREY, 5, side=BLUE, cells=(8, 3))
    crate(b, (0, 2, 0.6), (8, 7, 1.2), DARK, 0, 9)
    for x in (-3, 3):
        b.bar((x, 2, 1.6), (x * 0.5, 2, 6.4), 0.6, ORANGE, 6)
    crate(b, (0, 2, 6), (6.6, 6, 8), GOLD, 0, 3, id=FOIL, rough=0.25, metal=0.6, shade=1)
    crate(b, (0, 2, 14), (5.4, 5, 0.8), WHITE, 0, 9)
    for f in (-1, 1):
        b.bar((3.2 * f, 2, 10), (6 * f, 2, 10), 0.35, STEEL, 5)
        panel(b, (12.4 * f, 0.6, 6.2), 12.4, 8, 0.3, (4, 2))
        b.bar((12.4 * f, 2.6, 0.6), (12.4 * f, 2.6, 8), 0.35, STEEL, 5)
        crate(b, (12.4 * f, 2.6, 0.6), (3, 3, 0.6), DARK, 0, 9)
    P.dish(b, (0, 1.4, 17.2), 3.8, (0.25, -0.75, 0.7), n=16, rings=3)
    b.bar((0, 2, 14.6), (0, 1.8, 16.6), 0.5, STEEL, 6)
    crate(b, (-3.4, -4.6, 0.6), (4, 3, 2.6), WHITE, 0.1, 5)            # one works high up on a box
    man(b, -3.4, -4.6, 3.2, 1.2, RED, pose="work")
    man(b, 5, -5.4, 0.6, 2.2, BLUE)
    return [(0, -6, 14, CALM)]


@piece("drill rig", 1)
def drill_rig(b):
    patch(b, 14.5, 11.5, 1.2, SOIL, seed=55, n=20)
    for x in (-4.4, 4.4):
        for y in (-2.6, 5.4):
            b.bar((x, y, 0.8), (x * 0.22, 1.4 + (y - 1.4) * 0.22, 20.6), 0.42, RED, 5)
    for z in (6, 11.4, 16):
        k = 1 - 0.78 * (z - 0.8) / 19.8
        q = [V(x * k, 1.4 + y * k, z) for x, y in ((-4.4, -4), (4.4, -4), (4.4, 4), (-4.4, 4))]
        for p, e in zip(q, q[1:] + q[:1]):
            b.bar(p, e, 0.28, RED, 4)
        b.bar(q[0], q[1] + (0, 0, 4.2), 0.2, RED, 4)
    crate(b, (0, 1.4, 20.2), (3, 3, 1.6), GOLD, 0, 9)
    blink(b, (0, 1.4, 22.4), 0.7)
    b.bar((0, 1.4, 1), (0, 1.4, 20), 0.55, STEEL, 7, metal=1, rough=0.25)
    crate(b, (0, 1.4, 8), (3.2, 3.2, 3), TEAL, 0, 9, rough=0.35)
    upright(b, (0, 1.4, 0.9), [(2.8, 0), (1.4, 1.6), (0.6, 1.9)], SOIL, 10, id=ROCK)
    crate(b, (-9.4, 1, 0.8), (5, 5, 5), ORANGE, 0.1, 5, side=VENT)
    round_(b, [(-7, 0.6, 4.4), (-5, -0.6, 5.4), (-2, 0.4, 7.6), (-0.8, 1, 9)], 0.35, BLACK, 5)
    for k in range(5):                                                 # the cores they took out
        rod(b, (6.6 + 0.0 * k, -5 + 1.5 * k, 2.2), (11.6, -5 + 1.5 * k, 2.2), 0.6, np.array(SOIL) * (0.6 + 0.2 * k), 7, WHITE)
    for x in (7.6, 10.6):
        crate(b, (x, -2, 0.7), (0.7, 7.6, 1.0), DARK, 0, 9)
    man(b, -3.6, -6.6, 0.9, 0.9, GOLD, pose="work")
    return [(0, -6, 12, GLOW)]


# ---- row 2: the moon town
@piece("habitat modules", 2)
def habitat_modules(b):
    pad(b, 88, 38, 0.6, GREY, 7, side=TEAL, cells=(10, 3))
    with plain(b):
        barrel(b, -40, 20, 4, 13, 9.5, NAVY, 16, 7, WHITE, ring=NAVY, vary=0.0)
        barrel(b, -26, 10, 7, 30, 7.5, SAND, 14, 5, ORANGE, ring=SAND, vary=0.0)
        upright(b, (31, 4, 0.6), [(8, 0), (8, 3), (8, 18), (6.4, 23), (3, 25.6), (0.1, 26)], pick(WHITE, PINE, PINE, WHITE, WHITE), 16, vary=0, rough=0.4, shade=0.95)
    belt(b, -32, 13, 4, 13, 9.6, 0.10, 0.52, m=6)
    belt(b, -33, 14, 4, 13, 9.62, -0.42, -0.18, ORANGE, HULL, 6)
    belt(b, -20, 5, 7, 30, 7.6, 0.02, 0.50, m=4)
    for x in (-18, 2):
        upright(b, (x, 6, 21), [(3.4, 0), (3.4, 3)], GREY, 8)
    for x in (-31, -10, 11):                                           # they stand in cradles
        crate(b, (x, 4, 0.6), (4, 15, 5.5), DARK, 0, 9)
        hoop(b, (x, 4, 13), (1, 0, 0), 9.7, 0.6, GREY, 16, 4)
    t = np.linspace(-2.6, -0.5, 5)
    net(b, [np.stack([31 + 8.1 * np.cos(t), 4 + 8.1 * np.sin(t), 0 * t + z], 1) for z in (13, 16.6)], DARK, ROOMS, vary=0.3, shade=0.95)
    round_(b, [(18, 4, 12), (22, 4, 12), (26, 4, 12)], 4, ORANGE, 10)
    door(b, 31, -3.6, 0.6, 4.6, 7.4, ORANGE)
    door(b, -10, -6.2, 0.6, 4.6, 7.4, TEAL)
    for x, h in ((-22, 8), (6, 5)):
        b.bar((x, 7, 37), (x, 7, 37.4 + h), 0.3, STEEL, 5)
        blink(b, (x, 7, 37.8 + h), 0.8)
    P.dish(b, (-8, 7, 40.4), 4.2, (0.4, -0.8, 0.8), n=14, rings=3)
    post(b, 19, -13, 13, 0.6)
    post(b, -36, -13, 13, 0.6)
    man(b, -3, -13, 0.6, -1.0, ORANGE, 6.6, "wave")
    man(b, 24, -13, 0.6, 2.4, GOLD, 6.6, "carry")
    tree(b, -25, -12, 0.6, 9)
    return [(-10, -16, 20, GLOW), (28, -16, 20, GLOW)]


@piece("glass garden", 2)
def glass_garden(b):
    pad(b, 46, 39, 0.6, GREY, oval=True, cells=(16, 4), side=TEAL)
    upright(b, (0, 0, 0.6), [(18.6, 0), (18.6, 3.4), (17.6, 4.4)], pick(WHITE, TEAL), 24, vary=0.05, rough=0.4, shade=0.95)
    b.lathe((0, 0, 4.0), [(17.4, 0), (12, 1.6), (5, 3.2), (0.1, 3.6)], (0.08, 0.19, 0.03), 16, pattern=21, rough=0.95)
    for x, y, h, k in ((-7, 3, 17, "round"), (6, 5, 18.5, "round"), (0, -5, 11, "round"), (11, -4, 11, "fir"), (-12, -5, 9, "fir"), (-3, 9, 16, "fir")):
        tree(b, x, y, 6.0 - math.hypot(x, y) * 0.12, h, (LEAF, (0.20, 0.33, 0.03))[x > 0], k, 10)
    for k in range(16):
        a = k * 0.393 + 0.1
        b.ball((15 * math.cos(a), 15 * math.sin(a), 5.2), 1.1, (GOLD, RED, WHITE, (0.16, 0.36, 0.05))[k % 4], 6, shade=1, rough=0.8)
    cage(b, (0, 0, 4.4), 18, 14, thick=0.016)
    for k in range(12):
        a = k * math.pi / 6 + 0.2
        lamp(b, (18.9 * math.cos(a), 18.9 * math.sin(a), 2.4), 0.5, WARM, 6)
    for f in (-1, 1):
        man(b, 10 * f, -17.0 + 1.2, 0.6, FRONT + f * 0.4, (ORANGE, BLUE)[f > 0], 6.4, ("wave", "stand")[f > 0])
    door(b, 0, -18.0, 0.6, 5, 7.4, ORANGE, 0)
    return [(0, -21, 22, GLOW), (0, 0, 16, (0.2, 0.3, 0.1))]


@piece("control tower", 2)
def control_tower(b):
    pad(b, 44, 34, 0.6, GREY, 6, edge=STRIPES, cells=(7, 4))
    with plain(b):
        upright(b, (-6, 3, 0.6), [(8.6, 0), (8.4, 6), (5.6, 10), (4.8, 19), (4.5, 28), (4.8, 36), (8.0, 40.4)], pick(WHITE, RUST, RUST, RUST, RUST, WHITE), 16, vary=0, rough=0.4, shade=0.95)
        crate(b, (11, 4, 0.6), (18, 18, 12), SAND, 0, 18, vary=0, rough=0.5)      # the house beside it
    upright(b, (-6, 3, 41), [(8.4, 0), (10.2, 5.4)], DARK, 10, id=ROOMS, vary=0.2, rough=0.2, shade=1)
    upright(b, (-6, 3, 40.4), [(8.0, 0), (10.0, 0.3), (8.4, 0.7)], WHITE, 16)
    upright(b, (-6, 3, 46.4), [(10.2, 0), (11.2, 0.6), (11.0, 1.7), (6, 3.4), (0.1, 3.8)], pick(WHITE, WHITE, RUST, RUST), 16, rough=0.4, shade=1)
    b.bar((-6, 3, 50), (-6, 3, 58.6), 0.35, STEEL, 5)
    for z, l in ((53, 2.6), (55.4, 1.8)):
        b.bar((-6 - l, 3, z), (-6 + l, 3, z), 0.18, WHITE, 4)
    blink(b, (-6, 3, 59.3), 1.0)
    P.dish(b, (0, 1, 51.8), 2.6, (0.6, -0.7, 0.6), n=12, rings=2)
    for z in (13, 20, 27, 34):                                         # a strip of windows up the shaft
        t = np.linspace(-2.0, -1.14, 2)
        r = np.interp(z, (10.6, 19.6, 28.6, 36.6), (5.6, 4.8, 4.5, 4.8)) + 0.12
        net(b, [np.stack([-6 + r * np.cos(t), 3 + r * np.sin(t), 0 * t + i], 1) for i in (z, z + 3)], DARK, ROOMS, vary=0.3, shade=1)
    net(b, [[(x, -5.1, z) for x in (3, 8, 13, 19)] for z in (7.4, 10.6)], DARK, ROOMS, vary=0.3, shade=1)
    crate(b, (11, 4, 12.6), (19.4, 19.4, 1.2), BLUE, 0, 9)
    crate(b, (14, 7, 13.8), (7, 6, 4), GREY, 0, 5, id=VENT)
    upright(b, (6, 5, 13.8), [(2.4, 0), (2.4, 4), (0.1, 5.4)], pick(ORANGE, WHITE), 10)
    door(b, 11, -5, 0.6, 5, 5.8, TEAL, 0)
    man(b, 3, -11, 0.6, -1.8, GOLD, 6.6)
    man(b, 6.4, -11.4, 0.6, -2.4, TEAL, 6.6, "wave")
    post(b, -17, -9, 13, 0.6)
    return [(-6, -12, 20, GLOW), (11, -10, 14, GLOW)]


@piece("hangar with shuttle", 2)
def hangar(b):
    pad(b, 84, 37, 0.6, GREY, 6, edge=STRIPES, cells=(9, 4))
    q = outline([(37, 0), (37, 17), (21, 36), (-21, 36), (-37, 17), (-37, 0)], 14)            # a hall with slanted shoulders, no round arch: those stand on the deck already
    arch = lambda s, y: np.stack([q[:, 0] * s, 0 * q[:, 0] + y, 0.6 + q[:, 1] * s], 1)
    K = dict(vary=0, smooth=False, out=(0, 4, 8))
    with plain(b):
        net(b, [arch(1, -7), arch(1, 15.5)], NAVY, rough=0.42, shade=0.95, **K)
        net(b, [arch(0.92, -7), arch(0.92, 15)], GREY, rough=0.5, shade=0.8, vary=0, smooth=False)
        net(b, [arch(1.035, -7.6), arch(0.92, -7.6)], NAVY, rough=0.4, shade=1, vary=0)
        net(b, [arch(1.035, -7.6), arch(1.035, -4.6)], WHITE, rough=0.4, shade=1, **K)
        net(b, [arch(0.96, 14.8) * (1, 1, k) + (0, 0, 0.6 * (1 - k)) for k in (0, 1)], SAND, vary=0, shade=0.75)
        crate(b, (0, -8.0, 33.2), (21, 1.6, 8.4), WHITE, 0, 30, vary=0, shade=1)              # its sign: a planet with a ring, white and orange on dark blue
        crate(b, (0, -8.9, 33.8), (19.8, 0.4, 7.2), NAVY, 0, 30, vary=0, shade=1)
    disc(b, (0, -9.2, 37.4), (0, -1, 0), 2.7, HONEY, 16, rough=0.5, shade=1)
    e = np.linspace(0, 2 * math.pi, 17)
    e = [V(5.4 * math.cos(i), -9.5, 37.4 + 1.5 * math.sin(i) + 1.6 * math.cos(i)) for i in e]
    for i, o in zip(e, e[1:]):
        b.bar(i, o, 0.36, WHITE, 4, shade=1)
    for x in (-18, 0, 18):                                             # lamps under the roof, light at the back
        b.box((x, 3, 31 - abs(x) * 0.12), (9, 2, 0.6), WARM, pattern=255, bottom=True)
        b.box((x, 14.4, 12), (8, 0.4, 5), (1.0, 0.72, 0.34), pattern=255)
    P.shuttle(b, (1, -2.5, 12), (-1.0, -0.2, 0.03), 15.5, ORANGE, 0)
    for x, y in ((-7, -4.1), (9, 5), (11, -6)):
        b.bar((x, y, 0.6), (x, y, 10.6), 0.7, STEEL, 6)
        b.cylinder((x, y, 0.6), 1.6, 1.2, BLACK, 8)
    crate(b, (-26, 4, 0.6), (9, 9, 7), GOLD, 0.1, 5, side=VENT)
    crate(b, (-26, 4, 7.6), (6, 6, 5), BLUE, -0.1, 5)
    crate(b, (26, 6, 0.6), (8, 7, 11), RED, 0, 5, side=VENT)
    man(b, -14, -11, 0.6, 0.3, TEAL, 6.6, "work")
    man(b, 20, -10, 0.6, -2, GOLD, 6.6, "wave")
    man(b, 24.5, -11, 0.6, -1.4, BLUE, 6.6)
    for x in (-38.6, 38.6):
        blink(b, (x * 0.985, -7.6, 18.6), 0.7)
        post(b, x, -13, 14, 0.6)
    P.dish(b, (-24, 2, 38), 5, (0.5, -0.8, 0.8), n=16, rings=3)
    b.bar((-24, 2, 32), (-24, 2, 38), 0.8, STEEL, 6)
    return [(0, -10, 26, (0.55, 0.38, 0.16)), (-36, -16, 14, GLOW), (36, -16, 14, GLOW)]


@piece("radar station", 2)
def radar_station(b):
    pad(b, 60, 39, 0.6, GREY, 7, side=BLUE, cells=(8, 4))
    with plain(b):
        upright(b, (5, 5, 0.6), [(11, 0), (10.4, 9), (8.6, 11), (4.0, 13), (3.4, 24)], pick(PINE, WHITE, PINE, PINE), 18, vary=0, rough=0.4, shade=0.95)
        upright(b, (-21, 4, 0.6), [(5, 0), (5, 10), (3, 13), (0.1, 14)], pick(SAND, WHITE, WHITE), 12, vary=0, rough=0.4)
    t = np.linspace(-2.7, -0.4, 5)
    net(b, [np.stack([5 + r * np.cos(t), 5 + r * np.sin(t), 0 * t + z], 1) for r, z in ((10.85, 4.8), (10.65, 8.4))], DARK, ROOMS, vary=0.3, shade=1)
    for a in (0.4, 2.7, 4.7):
        b.bar((5 + 8 * math.cos(a), 5 + 8 * math.sin(a), 11), (5 + 2.6 * math.cos(a), 5 + 2.6 * math.sin(a), 24), 0.6, ORANGE, 6)
    P.dish(b, (5, 4, 36), 20, (-0.35, -0.72, 0.62), n=28, rings=6)
    P.dish(b, (-21, -4, 6.4), 6, (0.3, -0.85, 0.6), n=16, rings=3)
    b.bar((-21, -4, 0.6), (-21, -4, 6), 0.8, STEEL, 6)
    lattice(b, (24, 8, 0.6), (24, 8, 40), 3, 0.28, RED, 5)
    blink(b, (24, 8, 41), 1.0)
    man(b, -9, -12, 0.6, -0.8, ORANGE, 6.6, "work")
    crate(b, (-6, -13.4, 0.6), (3, 3, 4), GREY, 0.3, 9)
    post(b, 20, -13, 13, 0.6, light=COOL)
    door(b, 5, -5.8, 0.6, 4, 3.6, ORANGE, 0)
    return [(5, -12, 20, GLOW), (20, -16, 14, CALM)]


@piece("fuel farm", 2)
def fuel_farm(b):
    pad(b, 82, 36, 0.6, GREY, 6, edge=STRIPES, cells=(9, 3))
    for x, r, c in ((-27, 11, RUST), (0, 9, PINE)):                   # balls on legs
        z = r + 6
        a = np.linspace(-math.pi / 2, math.pi / 2, 9)
        with plain(b):
            upright(b, (x, 4, z), [(max(r * math.cos(i), 0.05), r * math.sin(i)) for i in a], pick(c, c, c, WHITE, c, c, c, c), 16, vary=0, rough=0.32, shade=0.95)
        for k in range(6):
            q = k * math.pi / 3 + 0.3
            b.bar((x + r * 1.02 * math.cos(q), 4 + r * 1.02 * math.sin(q), 0.6), (x + r * 0.96 * math.cos(q), 4 + r * 0.96 * math.sin(q), z + 1), 0.7, STEEL, 6)
        hoop(b, (x, 4, z + r + 0.6), (0, 0, 1), 2.6, 0.22, GOLD, 10, 4)
        b.bar((x, 4, z + r), (x, 4, z + r + 4), 0.3, STEEL, 5)
        blink(b, (x, 4, z + r + 4.6), 0.8)
    for x, h, c in ((19, 33, SAND), (31.5, 26, NAVY)):
        with plain(b):
            upright(b, (x, 5, 0.6), [(5.6, 0), (5.6, h * 0.12), (5.6, h * 0.62), (5.6, h * 0.70), (5.6, h * 0.86), (3.6, h * 0.95), (0.1, h)], pick(DARK, c, WHITE, c, c, WHITE), 14, vary=0, rough=0.35, shade=0.95)
        for z in np.arange(2, h * 0.9, 2.4):
            b.bar((x - 0.9, -1.0, z), (x + 0.9, -1.0, z), 0.16, GOLD, 4)
        for f in (-0.9, 0.9):
            b.bar((x + f, -1.0, 0.6), (x + f, -1.0, h * 0.9), 0.2, GOLD, 4)
    for z, c, y in ((3, RED, -8), (5.2, GOLD, -7.2)):
        round_(b, [(-35, y, z), (-20, y, z), (0, y, z), (20, y, z), (34, y, z)], 0.95, c, 8, rough=0.35)
        for x in (-27, 0, 19):
            b.bar((x + z - 4, y, z), (x + z - 4, -1, z + 4), 0.7, c, 6, rough=0.35)
    for x in (-34, -12, 10, 33):
        crate(b, (x, -7.6, 0.6), (1.4, 3, 5.4), DARK, 0, 9)
    hoop(b, (10, -9.6, 3.4), (0, 1, 0), 1.8, 0.28, WHITE, 12, 4)
    man(b, 10, -12.6, 0.6, math.pi / 2, TEAL, 6.6, "work")
    man(b, -16, -13, 0.6, -1.3, GOLD, 6.6)
    return [(-16, -14, 20, GLOW), (22, -13, 20, GLOW)]


@piece("rocket pad", 2)
def rocket_pad(b):
    pad(b, 46, 39, 1.0, GREY, oval=True, cells=(14, 4), side=GOLD, edge=STRIPES)
    upright(b, (-4, 2, 1), [(12, 0), (11.4, 1.6), (6, 1.7), (5.4, 0.6)], pick(WHITE, ORANGE, DARK), 18, rough=0.45, shade=0.95)
    with plain(b):
        P.rocket(b, (-4, 2, 2.4), 56, BLUE, ORANGE)
    lattice(b, (10, 5, 1), (10, 5, 50), 4.4, 0.36, RED, 6)
    for z in (17, 32, 46):
        crate(b, (4.6, 4, z), (9, 2.2, 1.4), GOLD, 0.0, 9, side=STRIPES)
        crate(b, (10, 5, z), (6, 6, 0.6), STEEL, 0, 9)
        lamp(b, (10, 1.8, z + 2), 0.6, WARM, 6)
    blink(b, (10, 5, 51.2), 1.0)
    upright(b, (18.4, -4, 1), [(3, 0), (3, 7), (0.1, 9.4)], pick(TEAL, WHITE), 10, rough=0.35)
    round_(b, [(18, -5, 4), (12, -9, 1.6), (4, -8, 1.6), (-2, -4, 3.4)], 0.6, WHITE, 6)
    man(b, -14, -10, 1, 0.8, GOLD, 6.6, "wave")
    man(b, 8, -13, 1, 1.8, TEAL, 6.6)
    return [(-4, -12, 20, GLOW), (12, -10, 14, GLOW)]


@piece("solar field", 2)
def solar_field(b):
    patch(b, 47, 19.5, 0.5, SOIL, seed=31, n=30)
    for y, z, n in ((-9, 2.2, 4), (6, 6.0, 4)):
        for k in range(n):
            x = (k - (n - 1) / 2) * 20.5 + (0 if y < 0 else 3)
            panel(b, (x, y - 3, z), 18.4, 12, 0.78, (4, 3))
            b.bar((x, y + 1.4, 0.3), (x, y + 1.4, z + 4), 0.8, STEEL, 6)
            crate(b, (x, y + 1.4, 0.2), (3.4, 3.4, 0.8), DARK, 0, 9)
    crate(b, (0, -13.5, 0.4), (4, 3, 4.6), ORANGE, 0.1, 9, id=VENT)
    man(b, 5.5, -13.4, 0.4, 2.6, BLUE, 6.4, "work")
    man(b, -30, -14, 0.4, -1.2, GOLD, 6.4, "wave")
    for x, y, r in ((-41, -7, 2.6), (43, -5, 2.0), (39, -9, 1.2), (-21, -15, 1.1)):
        rock(b, x, y, r, int(50 + x), 10)
    b.bar((41, 6, 0.3), (41, 6, 19.4), 0.3, STEEL, 5)
    blink(b, (41, 6, 20), 0.8)
    return [(3, -16, 16, CALM)]


@piece("crystal garden", 2)
def crystal_garden(b):
    patch(b, 38, 18.5, 0.8, SOIL, seed=17, n=30)
    for x, y, s, c, n in ((-20, 5, 18, AQUA, 9), (2, 8, 16, HONEY, 8), (22, 4, 17.5, DEEP, 9), (-7, -5, 7, DEEP, 6), (12, -5, 6.5, AQUA, 6), (-30, -5, 7, HONEY, 6), (31, -6, 6, HONEY, 5)):
        P.stone(b, (x, y + 1, s * 0.05), s * 0.36, SOIL, 12, int(80 + x), (1.2, 0.9, 0.55))
        P.cluster(b, (x, y - s * 0.05, s * 0.10), s, c, n)
    for k in range(9):                                                 # a path of round plates
        x = -28 + 7 * k
        b.cylinder((x, -11.5 + 2.4 * math.sin(k * 0.9), 0.4), 2.3, 0.5, WHITE if k % 2 else GREY, 10, rough=0.5)
    man(b, -14, -11, 0.9, 1.9, ORANGE, 6.4, "work")
    man(b, 7, -13.4, 0.9, 1.2, TEAL, 6.4, "wave")
    for x in (-24, 18):
        post(b, x, -8, 11, 0.6)
    return [(-20, -6, 20, CALM), (2, -4, 16, GLOW), (22, -6, 20, (0.05, 0.16, 0.36))]


@piece("park with pond", 2)
def park_with_pond(b):
    pad(b, 86, 39, 0.5, GREY, 8, side=TEAL, cells=(10, 4))
    patch(b, 20, 16, 0.6, (0.09, 0.21, 0.03), (-21, 1, 0.4), "grass", 24, 5)
    patch(b, 17, 15, 0.6, (0.11, 0.23, 0.035), (24, 2, 0.4), "grass", 24, 6)
    upright(b, (1, 1, 0.5), [(11, 0), (11, 1.4), (9.8, 1.6), (9.7, 0.7)], WHITE, 20, rough=0.45, shade=0.95)
    disc(b, (1, 1, 1.6), (0, 0, 1), 9.8, (0.015, 0.16, 0.24), 20, rough=0.05, coat=1.0, shade=1)
    upright(b, (1, 1, 1.2), [(2.4, 0), (1.0, 2.4), (3.4, 5.0), (3.6, 5.6)], pick(WHITE, WHITE, TEAL), 12, rough=0.35)
    for k in range(9):                                                 # water that falls back
        a = k * 2 * math.pi / 9
        q = [V(1 + r * math.cos(a), 1 + r * math.sin(a), z) for r, z in ((0.4, 6.6), (1.6, 9.6), (3.6, 9.2), (5.4, 6.0), (6.4, 1.7))]
        for p, e in zip(q, q[1:]):
            b.bar(p, e, 0.2, (0.45, 0.75, 0.85), 4, rough=0.1, coat=1.0, shade=1)
    for x, y, h, k in ((-33, 4, 18, "round"), (-24, 9, 21, "fir"), (-15, 8, 16, "round"), (17, 10, 20, "round"), (28, 9, 22, "fir"), (36, 4, 15, "round"), (-29, -7, 8, "round")):
        tree(b, x, y, 0.8, h, (LEAF, (0.18, 0.33, 0.03))[int(x) % 2], k, 10)
    for x, y, r in ((-20, -8, 1.8), (-16, -9, 1.4), (20, -7, 1.9), (24, -9, 1.4), (33, -6, 1.7)):
        bush(b, x, y, 0.7, r)
    for k in range(12):
        x = (-36 + 2.2 * k) if k < 6 else (16 + 2.8 * (k - 6))
        b.ball((x, -11.4 + 0.8 * math.sin(k * 2), 1.2), 0.75, (GOLD, RED, WHITE)[k % 3], 6, shade=1)
    for x in (-9, 13):
        crate(b, (x, -13, 2.2), (8, 2.4, 0.5), ORANGE, 0, 9)
        crate(b, (x, -11.8, 3.2), (8, 0.5, 2.0), ORANGE, 0, 9)
        for f in (-3, 3):
            crate(b, (x + f, -13, 0.5), (0.7, 2.2, 1.7), DARK, 0, 9)
    man(b, -10.4, -13, 2.6, FRONT, BLUE, 6.4, "sit")
    man(b, 2.4, -14, 0.5, -1.1, GOLD, 6.4, "wave")
    man(b, 13.6, -13, 2.6, FRONT, RED, 6.4, "sit")
    for x in (-18, 21):
        post(b, x, -14, 12, 0.5)
    return [(-18, -17, 16, GLOW), (21, -17, 16, GLOW), (1, 1, 12, CALM)]


def tall_house(b, x, y, r, h, c, floors, top, n=10):
    """A round tower of windows and plates with a finished top"""
    z = np.linspace(7, h, floors * 2 + 1)
    for k in range(floors):
        upright(b, (x, y, 0.6), [(r * 0.97, z[2 * k]), (r * 0.97, z[2 * k + 1])], DARK, n, id=ROOMS, vary=0.3, rough=0.2, shade=0.95)
    with plain(b):
        upright(b, (x, y, 0.6), [(r * 1.15, 0), (r * 1.1, 5), (r, 7)], pick(c, WHITE), n + 4, vary=0, rough=0.4, shade=0.95)
        for k in range(floors):
            upright(b, (x, y, 0.6), [(r * 0.97, z[2 * k + 1]), (r * 1.06, z[2 * k + 1] + 0.25), (r * 1.06, z[2 * k + 2] - 0.25), (r * 0.97, z[2 * k + 2])], c, n, vary=0, rough=0.4, shade=0.95)
        upright(b, (x, y, 0.6 + h), top, pick(WHITE, c, c, c), n + 4, vary=0, rough=0.4, shade=1)


@piece("three towers", 2)
def three_towers(b):
    pad(b, 62, 32, 0.6, GREY, 6, side=ORANGE, cells=(8, 3))
    tall_house(b, -17, 4, 8, 40, PINE, 5, [(8.6, 0), (8.6, 1), (6, 4.6), (0.1, 6.4)])
    tall_house(b, 3, 5, 7, 52, SAND, 6, [(7.6, 0), (7.6, 1), (3, 3), (0.1, 3.6)])
    tall_house(b, 20.5, 3, 7.6, 27, RUST, 3, [(8.2, 0), (8.2, 1), (7, 4.2), (4, 6.6), (0.1, 7.6)])
    b.bar((3, 5, 56), (3, 5, 60.6), 0.35, STEEL, 5)
    blink(b, (3, 5, 61.0), 0.9)
    for p, q in (((-10, 4.4, 31), (-3, 4.8, 31)), ((9.4, 4.6, 20), (14, 3.6, 20))):    # bridges between them
        p, q = V(*p), V(*q)
        round_(b, [p, p * 0.7 + q * 0.3, p * 0.3 + q * 0.7, q], 2.3, pick(ORANGE, WHITE, ORANGE), 10, shade=1)
    for x, c in ((-17, ORANGE), (3, TEAL), (20.5, GOLD)):
        door(b, x, -4.6 if x < 0 else -2.8 if x < 10 else -5.4, 0.6, 4.4, 5.6, c, 0)
    for x, h in ((-27, 9), (-7, 8), (11.6, 8), (28, 8)):
        crate(b, (x, -9.6, 0.6), (4, 4, 1.8), WHITE, 0, 9)
        tree(b, x, -9.6, 2.2, h, kind=("round", "fir")[x in (-7, 28)])
    man(b, -13, -12, 0.6, -0.9, RED, 6.4)
    man(b, 17, -12, 0.6, -2.2, GOLD, 6.4, "wave")
    return [(-17, -11, 18, GLOW), (3, -10, 14, GLOW), (21, -11, 18, GLOW)]


@piece("cargo crane", 2)
def cargo_crane(b):
    for x in (-34, 34):
        crate(b, (x, 0, 0), (5, 34, 1.4), GOLD, 0, 9, side=HULL)
        for y in (-12, 12):
            lattice(b, (x, y, 1.4), (x * 0.92, y * 0.55, 41), 3, 0.38, ORANGE, 6.6)
            for f in (-1, 1):
                rod(b, (x - 1.4, y + 2.4 * f, 1.1), (x + 1.4, y + 2.4 * f, 1.1), 1.1, DARK, 8, STEEL)
        b.bar((x * 0.92, -7, 40), (x * 0.92, 7, 40), 0.9, ORANGE, 6)
    for y in (-5, 5):
        lattice(b, (-39, y, 43), (39, y, 43), 3, 0.34, ORANGE, 7)
    crate(b, (8, 0, 45), (10, 13, 5), GOLD, 0, 6.5, side=STRIPES)
    crate(b, (8, -7.5, 37.6), (5, 4, 4.6), WHITE, 0, 9)                # the cabin
    b.box((8, -9.6, 38.6), (4.2, 0.2, 2.8), BLACK, rough=0.08, coat=1)
    for x in (3, 13):
        for y in (-3, 3):
            b.bar((8 + (x - 8) * 0.7, y, 45), (x, y, 31), 0.2, STEEL, 4)
    crate(b, (8, 0, 22.4), (20, 9, 8.6), RED, 0, 6.6, side=VENT)
    net(b, [[(x, -4.6, z) for x in (-1.8, 4.7, 11.2, 17.8)] for z in (25.6, 27.6)], GOLD, STRIPES, vary=0, shade=1)
    for x, y, z, c in ((-19, 4, 0, TEAL), (-19, 4, 8.6, WHITE), (-21, -7, 0, BLUE), (3, 5, 0, ORANGE), (3, 5, 8.6, TEAL), (24, 6, 0, WHITE)):
        crate(b, (x, y, z), (20 if x != 24 else 13, 9, 8.6), c, 0.02 * (x % 3 - 1), 6.6, side=VENT, rough=0.5)
    blink(b, (-36, 0, 47), 0.9)
    man(b, 6, -9, 0, 1.4, GOLD, 6.6, "wave")
    man(b, 22, -8, 0, 2.6, TEAL, 6.6, "carry")
    return [(6, -9, 22, GLOW), (-24, -14, 14, GLOW)]


@piece("rover garage", 2)
def rover_garage(b):
    pad(b, 78, 37, 0.6, GREY, 6, side=ORANGE, cells=(9, 3))
    for n, (x, c, o) in enumerate(((-23, PINE, [(10.8, 0), (10.8, 11), (7, 15), (-7, 15), (-10.8, 11), (-10.8, 0)]), (0, RUST, [(10.8, 0), (10.8, 10), (0, 18), (-10.8, 10), (-10.8, 0)]), (23, NAVY, [(10.8, 0), (10.8, 15), (-10.8, 11.5), (-10.8, 0)]))):    # three low halls: slanted shoulders, a gable, a lean-to
        q = outline(o, 8)
        A = lambda s, y, x=x, q=q: np.stack([x + q[:, 0] * s, 0 * q[:, 0] + y, 0.6 + q[:, 1] * s], 1)
        with plain(b):
            net(b, [A(1, -1), A(1, 15)], c, vary=0, rough=0.42, smooth=False, out=(x, 6, 4), shade=0.95)
            net(b, [A(1.06, -1.5), A(0.84, -1.5)], c, vary=0, shade=1)
            net(b, [A(1.06, -1.5), A(1.06, 1)], WHITE, vary=0, smooth=False, out=(x, 0, 4), shade=1)
            net(b, [A(k, 13.6) for k in (0.05, 1)], SAND, vary=0, shade=0.7)
        b.box((x, 13.2, 7), (12, 0.3, 3), (1.7, 1.15, 0.5), pattern=255)
        crate(b, (x, -2.0, 11.2), (8.4, 0.8, 3.0), BLACK, 0, 9, id=VENT, shade=1)             # the number of the hall in dots
        for i in range(n + 1):
            disc(b, (x + (i - n / 2) * 2.5, -2.5, 12.7), (0, -1, 0), 0.95, WHITE, 10, shade=1)
    y0 = np.linspace(-32, -14, 4)                                      # one door is half down
    net(b, [np.stack([y0, 0 * y0 - 0.6, 0 * y0 + z], 1) for z in (7, 11.4)], SAND, VENT, vary=0, shade=0.95)
    for x, y, c in ((0, -4, WHITE), (24, -7, GOLD)):                   # rovers that come out
        for i in (-3.4, 3.4):
            for j in (-4.2, 0, 4.2):
                wheel(b, x + i, y + j, 1.7, 1.4, STEEL, math.pi / 2)
        crate(b, (x, y, 2.4), (6, 12, 2.4), c, 0, 6, rough=0.35)
        crate(b, (x, y + 0.6, 4.8), (5.2, 7, 3.2), BLACK, 0, 9, rough=0.12, top=c)
        for i in (-2, 2):
            lamp(b, (x + i, y - 6.1, 3.7), 0.6, WARM, 6)
    b.bar((35.6, 4, 0.6), (35.6, 4, 21), 0.4, STEEL, 5)
    blink(b, (35.6, 4, 21.6), 0.8)
    crate(b, (-24, -7, 0.6), (8, 5, 5), RED, 0.1, 5)
    man(b, -16, -10, 0.6, -0.8, ORANGE, 6.6, "work")
    man(b, 11.6, -10, 0.6, 2.8, TEAL, 6.6, "wave")
    return [(0, -14, 16, GLOW), (24, -16, 14, GLOW), (-23, -8, 14, GLOW)]


@piece("observatory", 2)
def observatory(b):
    patch(b, 27, 19.5, 1.2, SOIL, seed=44, n=26)
    with plain(b):
        upright(b, (0, 2, 0.6), [(15, 0), (15, 6), (14.6, 11), (15.8, 12), (15.8, 13.6)], pick(SAND, SAND, WHITE, WHITE), 20, vary=0, rough=0.5, shade=0.95)
    t = np.linspace(-2.75, -0.39, 6)
    net(b, [np.stack([15.1 * np.cos(t), 2 + 15.1 * np.sin(t), 0 * t + z], 1) for z in (6.4, 10.2)], DARK, ROOMS, vary=0.3, shade=1)
    a, L = np.radians((0, 18, 36, 54, 72, 90)), np.linspace(0, 2 * math.pi, 21) - math.pi / 2 - math.pi / 20 + 0.25     # the dome has an open slit to the front
    D = np.array([[(14.8 * math.cos(i) * math.cos(j), 2 + 14.8 * math.cos(i) * math.sin(j), 14 + 14.8 * math.sin(i)) for j in L] for i in a])
    with plain(b):
        net(b, D[:, 1:], NAVY, vary=0, rough=0.35, out=(0, 2, 14), shade=0.95)
    net(b, D[:, :2] * 0.93 + (0, 0.14, 1.0), BLACK, HULL, shade=0.6)
    for j in (0, 1):
        for p, q in zip(D[:, j], D[1:, j]):
            b.bar(p, q, 0.55, ORANGE, 5, rough=0.35, shade=1)
    e = math.pi * -0.5 + 0.25
    d = P.unit((math.cos(e) * 0.75, math.sin(e) * 0.75, 0.62))
    m = V(0, 2, 16)
    round_(b, [m + d * s for s in (4, 14, 14.2, 20, 20.2, 21.4)], [2.0, 2.0, 2.4, 2.4, 2.9, 2.9], pick(STEEL, GOLD, WHITE, GOLD, DARK), 14, vary=0.03, rough=0.3, shade=1)
    disc(b, m + d * 21.1, d, 2.6, (0.02, 0.07, 0.14), 12, rough=0.05, coat=1)
    door(b, -4, -12.6, 0.8, 4.4, 5.0, ORANGE, 2)
    b.bar((12, 8, 14), (12, 8, 35), 0.35, STEEL, 5)
    blink(b, (12, 8, 35.6), 0.9)
    for x, y, r in ((20, -6, 3.2), (23, -1, 1.7), (-21, -5, 2.4)):
        rock(b, x, y, r, int(60 + x), 12)
    man(b, 7, -15, 1.0, -1.2, BLUE, 6.4, "wave")
    post(b, -13, -14, 11, 0.8)
    return [(-4, -17, 16, GLOW)]


@piece("great wheel", 2)
def great_wheel(b):
    pad(b, 54, 24, 0.6, GREY, 6, edge=STRIPES, cells=(8, 2))
    m, R = V(0, 2, 33), 23.0
    for y in (-2.4, 2.4):
        hoop(b, m + (0, y, 0), (0, 1, 0), R, 0.75, lambda i, j: np.where((i % 4 < 2)[..., None], np.array(ORANGE), np.array(WHITE)), 24, 6, vary=0.03, rough=0.35, shade=1)
        for k in range(12):
            a = k * math.pi / 6
            b.bar(m + (0, y * 0.8, 0), m + (R * math.cos(a), y, R * math.sin(a)), 0.22, WHITE, 4, shade=1)
        for f in (-1, 1):
            b.bar((16 * f, y * 2.6 + 2, 0.6), m + (0, y * 1.7, 0), 1.0, TEAL, 7, rough=0.35)
    rod(b, m - (0, 5.6, 0), m + (0, 5.6, 0), 2.8, WHITE, 14, ORANGE, rough=0.35)
    disc(b, m - (0, 5.7, 0), (0, -1, 0), 1.6, WARM, 10, pattern=255)
    for k in range(12):
        a = k * math.pi / 6
        p = m + (R * math.cos(a), 0, R * math.sin(a))
        c = (TEAL, GOLD, RED, BLUE)[k % 4]
        b.bar(p - (0, 2.6, 0), p + (0, 2.6, 0), 0.35, STEEL, 5)
        upright(b, p - (0, 0, 4.6), [(0.6, 0), (2.4, 0.9), (2.6, 2.2)], pick(DARK, c), 8, shade=1, rough=0.35)
        upright(b, p - (0, 0, 0.6), [(2.6, 0), (1.6, 1.2), (0.1, 1.6)], c, 8, shade=1, rough=0.35)
        b.cylinder(p - (0, 0, 2.4), 2.3, 1.8, (0.9, 0.62, 0.28) if k % 3 else (0.10, 0.16, 0.2), 8, pattern=255 if k % 3 else 0, rough=0.1)
        lamp(b, m + (R * math.cos(a + 0.26), -3.3, R * math.sin(a + 0.26)), 0.5, WARM, 5)
    crate(b, (0, -5, 0.6), (14, 6, 3.2), WHITE, 0, 5, top=GREY)        # where one gets in
    crate(b, (11.5, -6, 0.6), (6, 5, 8), TEAL, 0, 5, side=ROOMS)
    crate(b, (11.5, -6, 8.6), (7, 6, 0.8), ORANGE, 0, 9)
    for k in range(3):
        crate(b, (0, -8.6 - 0.9 * k, 0.6), (6, 1.0, 2.4 - 0.8 * k), STEEL, 0, 9)
    for x, c, p in ((-10, GOLD, "wave"), (-14, BLUE, "stand"), (5, ORANGE, "wave")):
        man(b, x, -7.6, 0.6, FRONT + 0.3, c, 6.4, p)
    return [(0, -11, 24, GLOW)]


@piece("saucer house", 2)
def saucer_house(b):
    patch(b, 23, 19.5, 0.6, SOIL, seed=71, n=26)
    for k in range(4):                                                 # legs
        a = k * math.pi / 2 + math.pi / 4
        d = V(math.cos(a), math.sin(a), 0)
        b.bar(d * 15.5 + (0, 0, 1), d * 9 + (0, 0, 14.6), 0.95, ORANGE, 7, rough=0.35)
        upright(b, d * 15.5, [(2.8, 0), (2.4, 1.2), (0.8, 1.8)], DARK, 10)
    upright(b, (0, 0, 0), [(4.6, 0), (4.2, 8), (4.6, 13)], pick(GREY, WHITE), 12, rough=0.4)
    with plain(b):
        upright(b, (0, 0, 12), [(4.6, 0), (13, 2.4), (18.4, 5.6), (19.4, 7.2)], pick(SAND, SAND, WHITE), 22, vary=0, rough=0.38, shade=0.85)
        upright(b, (0, 0, 23.8), [(18.6, 0), (18.4, 0.9), (12, 4.2), (6.6, 5.6)], pick(WHITE, RUST, RUST), 22, vary=0, rough=0.38, shade=1)
    upright(b, (0, 0, 19.2), [(19.4, 0), (17.6, 4.6)], DARK, 12, id=ROOMS, vary=0.25, rough=0.2, shade=1)
    upright(b, (0, 0, 29.4), [(6.6, 0), (6.2, 3)], DARK, 8, id=ROOMS, vary=0.3, shade=1)
    upright(b, (0, 0, 32.4), [(7, 0), (4, 2.4), (0.1, 3.2)], pick(ORANGE, WHITE), 14, shade=1)
    b.bar((0, 0, 35), (0, 0, 40.4), 0.3, STEEL, 5)
    blink(b, (0, 0, 41), 0.9)
    door(b, 0, -4.4, 0.6, 4.4, 6.6, TEAL, 2)
    for k in range(10):
        a = k * math.pi / 5 + 0.15
        lamp(b, (18.9 * math.cos(a), 18.9 * math.sin(a), 18.2), 0.5, WARM, 6)
    for x, y, h, k in ((-13, -12, 9, "round"), (15.5, -10.5, 10, "fir"), (11, -14.4, 6, "fir")):
        upright(b, (x, y, 0.3), [(2.4, 0), (2.7, 1.8), (0.3, 1.9)], pick(WHITE, (0.07, 0.05, 0.03)), 10)
        tree(b, x, y, 2.0, h, kind=k)
    man(b, 4.6, -13.4, 0.6, -1.2, GOLD, 6.4, "wave")
    man(b, -5.6, -14, 0.6, -1.9, RED, 6.4)
    return [(0, -10, 20, GLOW)]


def free(x, y):
    """The deck ends at its wall; before the gates to the bridges stay open"""
    return np.hypot(x, y) < P.EDGE - 14


def pieces(night=False):
    made = []
    for k, (name, ring, f) in enumerate(ALL):
        b = Builder(120, SKY, GROUND, 100 + k)
        lamps = f(b) or []
        for a in b.v:                                                  # the big planet lights everything here a little, as in the place itself; a piece may be turned to any side, so to all sides alike
            on = a["stuff"][:, 2] != 255
            up = 0.5 + 0.5 * a["normal"][:, 2:3].astype(float) / 127
            a["light"][:, :3] += (on[:, None] * (0.10 + (0.34 + 0.16 * up) * (0.36, 0.44, 0.52))).astype(np.float32)
            if ring:                                                   # the lamps on the ground before a piece shine up its front (more near the ground)
                n, z = a["normal"][:, :3].astype(float) / 127, a["pos"][:, 2:3].astype(float) / 32767 * 120
                a["light"][:, :3] += (on[:, None] * np.clip(-n[:, 1:2] * 0.8 + 0.1, 0, 1) * np.exp(-z / (12 if ring == 1 else 26)) * (0.38, 0.27, 0.14)).astype(np.float32)
        made.append(dict(name=name, ring=ring, b=b, lamps=lamps))
    return made
