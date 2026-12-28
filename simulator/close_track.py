"""What stands close around the board on the race track: tools and prizes at the edge, then stalls, crews and fans, then whole buildings, parks and stands.

Every piece stands on z = 0 around its middle and looks to -y. close3d.py sets them around any paper, bake.py keeps them in places/close_track.npz"""
import math

import numpy as np

import place_track as P
from build3d import Builder
from place_track import BLUE, DARK, ORANGE, RED, STEEL, SUN, TAR, TEAL, WHITE, disc, flag, sheet, skin

SKY, GROUND = (0.50, 0.58, 0.70), (0.31, 0.29, 0.25)                    # a little brighter than the place: many fronts look away from the sun
FRONT, PI = -math.pi / 2, math.pi
GRASS, WOOD, CREAM, BRICK, STONE, PAVE = (0.135, 0.275, 0.030), (0.30, 0.165, 0.070), (0.74, 0.62, 0.42), (0.36, 0.105, 0.055), (0.42, 0.40, 0.36), (0.33, 0.325, 0.31)
GLASS, GOLD, RUBBER, LEAF = (0.022, 0.050, 0.070), (0.88, 0.56, 0.13), (0.020, 0.020, 0.022), ((0.10, 0.24, 0.035), (0.15, 0.29, 0.04), (0.06, 0.17, 0.035), (0.24, 0.30, 0.04))
SKIN, HAIR = ((0.52, 0.31, 0.20), (0.24, 0.13, 0.08), (0.62, 0.40, 0.28), (0.38, 0.21, 0.13)), ((0.04, 0.025, 0.015), (0.16, 0.08, 0.03), (0.42, 0.28, 0.10), (0.10, 0.10, 0.10))
JEANS, NAVY, KHAKI = (0.05, 0.09, 0.19), (0.015, 0.025, 0.07), (0.30, 0.24, 0.14)


# ---- tools
def rot(x=0.0, y=0.0, z=0.0):
    """Turn around x, then y, then z"""
    a, b, c, d, e, f = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    return np.array([[e, -f, 0], [f, e, 0], [0, 0, 1]]) @ np.array([[c, 0, d], [0, 1, 0], [-d, 0, c]]) @ np.array([[1, 0, 0], [0, a, -b], [0, b, a]])


def put(b, at, R, draw, size=1.0):
    """Something that is drawn upright by draw(builder), then made larger, turned by R and set at a place"""
    t = Builder(b.extent, b.sky, b.ground, int(b.rng.integers(1 << 30)))
    draw(t)
    v, i, _ = t.mesh()
    p, n = v["pos"][:, :3] / 32767 * b.extent * size @ R.T + np.asarray(at, float), v["normal"][:, :3] / 127.0 @ R.T
    v["pos"][:, :3], v["normal"][:, :3] = np.round(np.clip(p / b.extent, -1, 1) * 32767), np.round(np.clip(n, -1, 1) * 127)
    up, own = (0.5 + 0.5 * n[:, 2])[:, None], v["stuff"][:, 2] != 255
    v["light"][own, :3] = ((b.sky * up + b.ground * (1 - up)) * (0.55 + 0.45 * np.clip(p[:, 2] / 12, 0, 1))[:, None])[own]
    b.v.append(v)
    b.i.append(i.reshape(-1, 3).astype(np.int64) + b.n)
    b.n += len(v)


def pick(*c):
    """A colour for every column of a skin"""
    c = np.array(c, float)
    return lambda i, j: c[j % len(c)]


def rows(*c):
    """A colour for every row of a skin"""
    c = np.array(c, float)
    return lambda i, j: c[i % len(c)]


def patch(b, w, d, color, h=0.35, at=(0, 0), wild=0.0, corner=5.0, n=40, edge=None, **k):
    """A thin piece of ground with round corners; wild = how uneven its edge is"""
    a = np.linspace(0, 2 * PI, n + 1)
    r = (np.abs(np.cos(a)) ** corner + np.abs(np.sin(a)) ** corner) ** (-1 / corner)
    if not wild:                                                         # many places at the corners, few along the sides
        u, v = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** (2 / corner), np.sign(np.sin(a)) * np.abs(np.sin(a)) ** (2 / corner)
        a, r = np.arctan2(v, u), np.hypot(u, v)
    if wild:
        f, g = b.rng.uniform(0, 6, 2)
        q = 1 - wild * (0.5 + 0.25 * np.sin(3 * a + f) + 0.25 * np.sin(7 * a + g))
        r = r * q
    x, y = np.cos(a) * r * w / 2, np.sin(a) * r * d / 2
    ring = lambda s, z: np.stack([at[0] + x * s, at[1] + y * s, 0 * x + z], 1)
    skin(b, [ring(1.0, 0.0), ring(0.985, h)], np.array(color) * 0.75 if edge is None else edge, rough=0.9, shade=0.9)
    if edge is not None:                                                 # a border of stone
        skin(b, [ring(0.985, h), ring(0.955, h + 0.02)], edge, rough=0.8, shade=1.0)
    b.add(np.vstack([[(*at, h)], ring(0.985 if edge is None else 0.955, h)]), np.tile((0, 0, 1.0), (n + 2, 1)), [(0, i + 1, i + 2) for i in range(n)], color, shade=1.0, **{"rough": 0.9, **k})


def lawn(b, w, d, h=0.4, at=(0, 0), wild=0.10, color=GRASS, **k):
    patch(b, w, d, color, h, at, wild, pattern=37, id=20, **{"rough": 0.95, **k})


def wheel(b, at, axis, r, w, rim=STEEL, n=14):
    """A wheel that stands; at = its middle, axis = the way out"""
    at, a = np.asarray(at, float), np.asarray(axis, float) / np.linalg.norm(axis)
    b.bar(at - a * w / 2, at + a * w / 2, r, RUBBER, n, rough=0.8)
    for s in (-1, 1):
        disc(b, at + a * s * w / 2, a * s, r, (0.026, 0.026, 0.028), n, rough=0.8)
        disc(b, at + a * s * (w / 2 + 0.04), a * s, r * 0.62, rim, n, rough=0.3, metal=0.5 if rim is STEEL else 0.0)
        disc(b, at + a * s * (w / 2 + 0.08), a * s, r * 0.20, DARK, 8)


def tyre(b, r=2.3, w=1.9, band=SUN, rim=None, n=13):
    """A racing tyre that lies on the ground, with a painted ring on its side"""
    e = r - 0.28 * w
    b.lathe((0, 0, 0), [(r * 0.60, 0.0), (e, 0.0), (r, 0.24 * w), (r, 0.76 * w), (e, w), (r * 0.86, w)], RUBBER, n, rough=0.75)
    b.lathe((0, 0, w), [(r * 0.86, 0), (r * 0.76, 0.02)], band, n, rough=0.6)
    b.lathe((0, 0, w), [(r * 0.76, 0.02), (r * 0.60, 0.0), (r * 0.56, -0.2), (r * 0.56, -w)], (0.026, 0.026, 0.028), n, rough=0.8)
    if rim is not None:
        disc(b, np.array((0, 0, w * 0.72)), np.array((0, 0, 1.0)), r * 0.57, np.array(rim) * 0.35, n)
        for k in range(5):
            q = k * 2 * PI / 5
            b.bar((0, 0, w * 0.86), (r * 0.56 * math.cos(q), r * 0.56 * math.sin(q), w * 0.84), r * 0.075, rim, 5, rough=0.25, metal=0.8)
        b.cylinder((0, 0, w * 0.7), r * 0.15, w * 0.28, SUN, 8, rough=0.3)


def guy(b, x, y, z=0.0, shirt=RED, pants=JEANS, turn=FRONT, pose="down", h=5.0, hat=None, head="hair", legs=True):
    """Somebody 5 cm tall; gives back the places of both hands. pose: down, up, one (one arm up), fwd, hip, sit (z = height of the seat), clap; legs=False when something hides them"""
    r, k, c, s = b.rng, h / 5.0, math.cos(turn), math.sin(turn)
    L = lambda f, q, u: np.array((x + k * (c * f - s * q), y + k * (s * f + c * q), z + k * u))
    low = -2.2 if pose == "sit" else 0.0
    skin_ = SKIN[r.integers(4)]
    for q in (-0.36, 0.36) if legs else ():
        if pose == "sit":
            b.bar(L(0.0, q, 0.25), L(1.35, q * 1.2, 0.30), 0.36 * k, pants, 5)
            b.bar(L(1.3, q * 1.2, 0.45), L(1.4, q * 1.2, -1.3), 0.29 * k, pants, 5)
        else:
            f = 0.22 if q > 0 else -0.16
            b.bar(L(f, q * 1.15, 0.25), L(0, q, 2.35), 0.34 * k, pants, 5)
            b.box(L(f + 0.2, q * 1.15, 0.0), (1.0 * k, 0.55 * k, 0.36 * k), DARK, turn)
    b.lathe(L(0, 0, low + 2.1), [(0.56 * k, 0), (0.68 * k, 1.35 * k), (0.42 * k, 1.75 * k), (0.2 * k, 1.95 * k)], shirt, 7, turn=turn, squash=1.32, rough=0.8)
    m = L(0.05, 0, low + 4.52)
    b.ball(m, 0.50 * k, skin_, 7, rough=0.6)
    if hat is None and head == "hair":
        b.ball(L(-0.10, 0, low + 4.68), 0.53 * k, HAIR[r.integers(4)], 6, squash=0.85, rough=0.9)
    elif head == "helmet":
        b.ball(L(0, 0, low + 4.58), 0.70 * k, hat, 8, rough=0.2, coat=1.0)
        b.box(L(0.42, 0, low + 4.42), (0.62 * k, 1.0 * k, 0.36 * k), GLASS, turn, rough=0.08, coat=1.0)
    elif hat is not None:
        b.lathe(L(0, 0, low + 4.62), [(0.55 * k, 0), (0.50 * k, 0.28 * k), (0.0, 0.48 * k)], hat, 8, rough=0.7)
        b.box(L(0.60, 0, low + 4.62), (0.55 * k, 0.75 * k, 0.09 * k), hat, turn, bottom=True)
    way = dict(down=((0.05, 1.02, 2.95), (0.35, 1.0, 2.15)), up=((0.10, 1.25, 4.35), (0.12, 1.05, 5.45)), fwd=((0.35, 0.98, 2.95), (1.25, 0.62, 3.05)), hip=((-0.15, 1.35, 3.0), (0.2, 0.75, 2.45)), sit=((0.35, 0.95, 2.95), (1.1, 0.7, 2.75)), clap=((0.45, 0.95, 3.2), (0.95, 0.25, 3.9)))
    hands = []
    for q in (-1, 1):
        e, g = way["up" if q > 0 else "down"] if pose == "one" else way[pose]
        a, e, g = L(0, 0.72 * q, low + 3.62), L(e[0], e[1] * q, low + e[2]), L(g[0], g[1] * q, low + g[2])
        b.bar(a, e, 0.23 * k, shirt, 4, rough=0.8)
        b.bar(e, g, 0.17 * k, skin_, 4)
        hands.append(g)
    return hands


def folk(b, n, box, z=0.0, h=4.6, up=0.2, turn=None):
    """Some people far away"""
    for _ in range(n):
        x, y = b.rng.uniform(box[0], box[1]), b.rng.uniform(box[2], box[3])
        P.person(b, x, y, z, P.TEAMS[b.rng.integers(8)][b.rng.integers(2)], b.rng.uniform(0, 6) if turn is None else turn, b.rng.random() < up, h)


def tree(b, x, y, h, color=None, z=0.0):
    P.tree(b, x, y, z, h, LEAF[b.rng.integers(4)] if color is None else color)


def bush(b, x, y, r, color=LEAF[0], z=0.0, flat=0.8):
    b.ball((x, y, z + r * flat * 0.7), r, color, 8, squash=flat, bumps=0.2, pattern=21, rough=0.9)


def flowers(b, x, y, r, colors, z=0.0, n=10):
    bush(b, x, y, r, LEAF[2], z, 0.55)
    for i in range(n):
        a, q = b.rng.uniform(0, 6.28), r * math.sqrt(b.rng.uniform(0, 0.8))
        b.ball((x + q * math.cos(a), y + q * math.sin(a), z + r * 0.38 + 0.50 * (r - q)), 0.36, colors[i % len(colors)], 4, rough=0.7)


def parasol(b, x, y, z, h, r, one, two, n=12):
    b.bar((x, y, z), (x, y, z + h), 0.16, WHITE, 5)
    a = np.linspace(0, 2 * PI, n + 1)
    ring = lambda q, u: np.stack([x + q * np.cos(a), y + q * np.sin(a), 0 * a + z + u], 1)
    skin(b, [ring(r, h * 0.76), ring(r, h * 0.80), ring(r * 0.55, h * 0.93), ring(0.05, h)][::-1], lambda i, j: np.where((j // 1 % 2 == 0)[..., None], np.array(one), np.array(two)), rough=0.75, shade=0.95)
    b.ball((x, y, z + h), 0.3, SUN, 5)


def awning(b, x0, x1, y, z, deep, drop, one, two, n=10):
    """A striped cloth over a counter, with a hem"""
    X = np.linspace(x0, x1, n + 1)
    line = lambda yy, zz: np.stack([X, 0 * X + yy, 0 * X + zz], 1)
    skin(b, [line(y - deep, z - drop - 0.9), line(y - deep, z - drop), line(y - deep * 0.5, z - drop * 0.35), line(y, z)], lambda i, j: np.where((j % 2 == 0)[..., None], np.array(one), np.array(two)), rough=0.75, shade=0.95)


def window(b, x, y, z, w, h, frame=WHITE, shut=None, bars=True, sill=True):
    """A window on a wall that looks to -y"""
    b.quad([(x - w / 2 - 0.22, y - 0.10, z - 0.22), (x + w / 2 + 0.22, y - 0.10, z - 0.22), (x + w / 2 + 0.22, y - 0.10, z + h + 0.22), (x - w / 2 - 0.22, y - 0.10, z + h + 0.22)], frame, rough=0.6)
    b.quad([(x - w / 2, y - 0.16, z), (x + w / 2, y - 0.16, z), (x + w / 2, y - 0.16, z + h), (x - w / 2, y - 0.16, z + h)], [np.array(GLASS) * 0.7] * 2 + [(0.10, 0.17, 0.23)] * 2, rough=0.08, coat=1.0)
    if bars:
        b.quad([(x - 0.11, y - 0.2, z), (x + 0.11, y - 0.2, z), (x + 0.11, y - 0.2, z + h), (x - 0.11, y - 0.2, z + h)], frame)
        b.quad([(x - w / 2, y - 0.2, z + h * 0.6), (x + w / 2, y - 0.2, z + h * 0.6), (x + w / 2, y - 0.2, z + h * 0.6 + 0.2), (x - w / 2, y - 0.2, z + h * 0.6 + 0.2)], frame)
    if shut is not None:
        for s in (-1, 1):
            b.box((x + s * (w / 2 + 0.25 + w * 0.24), y - 0.15, z - 0.1), (w * 0.46, 0.3, h + 0.2), shut, bottom=True, rough=0.7)
    if sill:
        b.box((x, y - 0.35, z - 0.55), (w + 1.0, 0.8, 0.35), frame, bottom=True)


def door(b, x, y, w=3.6, h=7.0, color=WOOD, frame=WHITE):
    b.box((x, y - 0.12, 0), (w + 0.9, 0.4, h + 0.5), frame, rough=0.7)
    b.box((x, y - 0.25, 0.3), (w, 0.4, h - 0.3), color, rough=0.5)
    b.quad([(x - w * 0.28, y - 0.48, h * 0.58), (x + w * 0.28, y - 0.48, h * 0.58), (x + w * 0.28, y - 0.48, h * 0.86), (x - w * 0.28, y - 0.48, h * 0.86)], GLASS, rough=0.1, coat=1.0)
    b.ball((x + w * 0.34, y - 0.55, h * 0.45), 0.2, GOLD, 4, metal=1.0, rough=0.3)


def roof(b, x, y, w, d, z, h, color, wall, along=True, over=1.2, n=6):
    """A roof with two slopes in rows of tiles. along: its ridge runs along the front, else it shows a gable to the front"""
    R = np.eye(3) if along else rot(z=PI / 2)
    if not along:
        w, d = d, w
    at = lambda u, v, q: tuple(R @ (u, v, q) + (x, y, z))
    s = h / (d / 2)
    for e in (-1, 1):
        for i in range(n):
            v0, v1 = (d / 2 + over) * (1 - i / n), (d / 2 + over) * (1 - (i + 1) / n)
            z0, z1 = (d / 2 - v0) * s, (d / 2 - v1) * s
            c = np.array(color) * (0.90 + 0.20 * (i % 2)) * b.rng.uniform(0.94, 1.06)
            b.quad([at(-w / 2 - over, e * v0, z0 + 0.45), at(w / 2 + over, e * v0, z0 + 0.45), at(w / 2 + over, e * v1, z1 + 0.18), at(-w / 2 - over, e * v1, z1 + 0.18)][::-e or 1], c, rough=0.85, pattern=3, shade=1.0)
            b.quad([at(-w / 2 - over, e * v0, z0 + 0.45), at(w / 2 + over, e * v0, z0 + 0.45), at(w / 2 + over, e * v0, z0 + 0.0), at(-w / 2 - over, e * v0, z0 + 0.0)], c * 0.55, rough=0.9)
        P3 = [at(e * w / 2, -d / 2, 0), at(e * w / 2, d / 2, 0), at(e * w / 2, 0, h)]
        b.add(P3, np.tile(R @ (e, 0, 0), (3, 1)), [(0, 1, 2)], wall, rough=0.9, pattern=4)
        for f in (-1, 1):                                                # boards along the edge of the gable
            b.quad([at(e * (w / 2 + over), f * (d / 2 + over), -over * s - 0.1), at(e * (w / 2 + over), f * (d / 2 + over), -over * s + 0.8), at(e * (w / 2 + over), 0, h + 0.5), at(e * (w / 2 + over), 0, h - 0.4)], np.array(WOOD) * 0.8, rough=0.8)
    b.bar(at(-w / 2 - over, 0, h + 0.2), at(w / 2 + over, 0, h + 0.2), 0.42, np.array(color) * 0.8, 6, rough=0.8)


def segments(b, x, y, z, h, number, color):
    """A digit made of seven glowing bars, seen from -y"""
    w, t, on = h * 0.5, h * 0.11, dict(zip("0123456789", ("abcdef", "bc", "abged", "abgcd", "fgbc", "afgcd", "afgedc", "abc", "abcdefg", "abcdfg")))[str(number)]
    spot = dict(a=(0, h, 1), g=(0, h / 2, 1), d=(0, 0, 1), f=(-1, h * 0.75, 0), b=(1, h * 0.75, 0), e=(-1, h * 0.25, 0), c=(1, h * 0.25, 0))
    for q in on:
        u, v, flat = spot[q]
        a, c = (w / 2 - t * 0.6, t / 2) if flat else (t / 2, h / 4 - t * 0.6)
        u = x + u * w / 2
        b.quad([(u - a, y, z + v - c), (u + a, y, z + v - c), (u + a, y, z + v + c), (u - a, y, z + v + c)], color, pattern=255)


def squares(b, x, y, z, w, h, n=6, m=3, y1=None):
    """A field of black and white squares that looks to -y (y1: how far its top leans back)"""
    X, T = np.linspace(x - w / 2, x + w / 2, n + 1), np.linspace(0, 1, m + 1)
    skin(b, [[(q, y + (0 if y1 is None else y1 * t), z + h * t) for q in X] for t in T], lambda i, j: np.where(((i + j) % 2 == 0)[..., None], np.array((0.025, 0.025, 0.028)), np.array((0.80, 0.80, 0.78))), rough=0.5, shade=0.95)


def fence(b, x0, x1, y, h=5.0, color=WHITE, step=1.6, z=0.0):
    """A garden fence of boards"""
    for q in (0.3, 0.75):
        b.box(((x0 + x1) / 2, y + 0.2, z + h * q), (x1 - x0, 0.2, 0.35), color, bottom=True)
    for x in np.arange(x0 + 0.4, x1, step):
        b.quad([(x - 0.42, y, z), (x + 0.42, y, z), (x + 0.42, y, z + h * 0.86), (x - 0.42, y, z + h * 0.86)], color, rough=0.8)
        b.add([(x - 0.42, y, z + h * 0.86), (x + 0.42, y, z + h * 0.86), (x, y, z + h)], np.tile((0, -1.0, 0), (3, 1)), [(0, 1, 2)], color, rough=0.8)


def bench(b, x, y, turn=0.0, long=8.0, color=WOOD):
    def draw(t):
        for k in (-0.9, 0.0, 0.9):
            t.box((0, k, 1.75), (long, 0.7, 0.25), color, bottom=True, rough=0.7)
        for k in (2.7, 3.7):
            t.box((0, 1.35, k), (long, 0.2, 0.7), color, bottom=True, rough=0.7)
        for e in (-1, 1):
            t.box((e * long * 0.36, 0, 0), (0.35, 2.2, 1.75), DARK)
            t.bar((e * long * 0.36, 1.5, 0), (e * long * 0.36, 1.5, 4.3), 0.17, DARK, 4)
    put(b, (x, y, 0), rot(z=turn), draw)


def leaf(b, at, way, up, long, wide, color):
    """A folded leaf: at = where it begins"""
    at, way, up = np.asarray(at, float), np.asarray(way, float) / np.linalg.norm(way), np.asarray(up, float)
    s = np.cross(way, up)
    m, e = at + way * long * 0.45, at + way * long
    for q in (-1, 1):
        b.add([at, m + s * q * wide / 2 + up * wide * 0.22, e], np.tile(up - s * q * 0.5, (3, 1)), [(0, 1, 2)], np.array(color) * (1.15 if q > 0 else 0.85), rough=0.5, shade=0.95)


def wreath(b, at, r, R, n=26, wide=1.0, colors=(LEAF[0], (0.09, 0.27, 0.05), LEAF[1])):
    """Laurels around a ring that lies on the ground, turned by R"""
    for i in range(n):
        a = 2 * PI * i / n
        p, along, out = R @ (r * math.cos(a), r * math.sin(a), 0), R @ (-math.sin(a), math.cos(a), 0), R @ (math.cos(a), math.sin(a), 0)
        for q, k in ((1, 0.8), (-1, 0.8), (0.15, 0)):
            leaf(b, np.add(at, p) + R[:, 2] * 0.12 * (q > 0.5), along + out * q * k + R[:, 2] * 0.25, R[:, 2], 1.35 * wide, 0.75 * wide, colors[(i + int(q > 0)) % len(colors)])


# ---- row 0: things at the edge of the paper
def tyre_pile(b):
    put(b, (-1.2, 0.6, 0), rot(z=0.3), lambda t: tyre(t, 2.5, 2.0, SUN, None))
    put(b, (-1.0, 0.5, 2.0), rot(z=1.0), lambda t: tyre(t, 2.5, 2.0, SUN, STEEL))
    put(b, (2.75, -0.55, 2.32), rot(x=PI / 2 - 0.0, y=0.0, z=0.95) @ rot(x=-0.2), lambda t: put(t, (0, 0, -1), np.eye(3), lambda s: tyre(s, 2.4, 1.9, WHITE, STEEL)))


def jerry_can(b):
    c = (0.62, 0.035, 0.022)
    x, z = np.array((-2.3, 2.3, 2.3, 1.7, -1.2, -2.3, -2.3)), np.array((0, 0, 4.9, 5.6, 5.6, 4.7, 0))
    ring = lambda y, k, zz: np.stack([x * k, 0 * x + y, 2.8 + (z - 2.8) * zz], 1)
    skin(b, [ring(-1.0, 0.94, 0.96), ring(-1.15, 1.0, 1.0), ring(1.15, 1.0, 1.0), ring(1.0, 0.94, 0.96)], c, rough=0.4, coat=0.4)
    for y, n in ((-1.0, -1), (1.0, 1)):
        q = ring(y, 0.94, 0.96)[:-1]
        b.add(q, np.tile((0, n, 0.0), (6, 1)), [(0, i, i + 1) for i in range(1, 5)], c, rough=0.4, coat=0.4)
        for e in (-1, 1):                                                # the pressed cross
            b.bar((-1.6 * e, y * 1.04, 0.9), (1.5 * e, y * 1.04, 4.4), 0.24, np.array(c) * 1.25, 6, rough=0.35, coat=0.4)
    for y in (-0.55, 0, 0.55):
        b.bar((-1.0, y, 5.5), (-0.8, y, 6.4), 0.15, c, 5)
        b.bar((1.0, y, 5.5), (0.9, y, 6.4), 0.15, c, 5)
        b.bar((-0.85, y, 6.4), (0.95, y, 6.4), 0.17, c, 6)
    b.bar((1.75, 0, 5.1), (2.9, 0, 6.5), 0.5, DARK, 10, rough=0.4)
    b.bar((2.8, 0, 6.4), (3.1, 0, 6.76), 0.68, SUN, 10, rough=0.4)
    disc(b, np.array((3.1, 0, 6.76)), np.array((0.63, 0, 0.77)), 0.68, SUN, 10)
    put(b, (-4.1, -1.2, 0), rot(z=0.4), lambda t: (t.lathe((0, 0, 0), [(0.45, 0), (0.45, 0.3), (0.55, 0.9), (1.35, 2.3), (1.45, 2.35)], SUN, 14, rough=0.45), t.lathe((0, 0, 0.1), [(1.35, 2.25), (0.4, 0.8)], np.array(SUN) * 0.5, 14)))


def trolley(b):
    c = BLUE
    b.box((0, 0, 1.3), (6.6, 3.8, 5.0), c, rough=0.3, coat=0.7, bottom=True)
    for i, (z, h) in enumerate(((1.55, 1.5), (3.15, 1.0), (4.25, 0.8), (5.15, 0.8))):
        b.box((0, -1.95, z), (6.0, 0.25, h - 0.12), np.array(c) * 1.5 if i % 2 else (0.70, 0.70, 0.70), rough=0.3, coat=0.7, bottom=True)
        b.bar((-2.1, -2.25, z + h * 0.62), (2.1, -2.25, z + h * 0.62), 0.12, STEEL, 5, metal=1.0, rough=0.25)
    b.box((0, 0, 6.3), (7.0, 4.2, 0.35), DARK, rough=0.7, bottom=True)
    for x in (-2.6, 2.6):
        for y in (-1.3, 1.3):
            wheel(b, (x, y, 0.65), (0, 1, 0), 0.65, 0.5, STEEL, 9)
    b.bar((3.4, -1.5, 5.9), (4.2, -1.5, 6.4), 0.14, STEEL, 5, metal=1.0)
    b.bar((3.4, 1.5, 5.9), (4.2, 1.5, 6.4), 0.14, STEEL, 5, metal=1.0)
    b.bar((4.2, -1.6, 6.4), (4.2, 1.6, 6.4), 0.18, RED, 6)
    b.box((-1.9, 0.5, 6.65), (2.2, 1.4, 0.9), RED, 0.2, rough=0.4)       # things on the top
    b.bar((-2.6, 0.4, 7.9), (-1.2, 0.65, 7.9), 0.12, STEEL, 5)
    b.bar((-2.6, 0.4, 7.5), (-2.6, 0.4, 7.9), 0.1, STEEL, 4)
    b.bar((-1.2, 0.65, 7.5), (-1.2, 0.65, 7.9), 0.1, STEEL, 4)
    b.bar((0.2, -1.0, 6.85), (2.6, -0.5, 6.85), 0.17, STEEL, 6, metal=1.0, rough=0.25)
    b.bar((1.0, 0.9, 6.9), (1.9, 0.7, 6.9), 0.3, ORANGE, 7)
    b.bar((1.9, 0.7, 6.9), (3.0, 0.45, 6.9), 0.1, STEEL, 5, metal=1.0)
    b.cylinder((0.2, 1.3, 6.65), 0.45, 1.5, SUN, 9, rough=0.35)
    b.cylinder((0.2, 1.3, 8.15), 0.2, 0.35, WHITE, 6)


def helmet(b):
    a, r = np.linspace(0, 2 * PI, 25), np.array((1.95, 2.25, 2.42, 2.45, 2.35, 2.05, 1.5, 0.8, 0.02))
    z = np.array((0.25, 0.55, 1.2, 2.0, 2.8, 3.55, 4.15, 4.5, 4.62))
    net = np.stack([np.outer(r, np.cos(a)) * 1.0, np.outer(r, np.sin(a)) * 1.18 - 0.25 * (z[:, None] < 1.4), np.repeat(z[:, None], 25, 1)], 2)
    band = lambda i, j: np.where(((j - 18) % 24 < 1)[..., None] | ((j - 17) % 24 < 1)[..., None], np.array(SUN), np.where((i < 2)[..., None], np.array(WHITE), np.where(((j + i) % 12 < 3)[..., None], np.array(WHITE), np.array(RED))))
    put(b, (0, 0, 0), rot(z=0.45), lambda t: helmet_parts(t, net, band))
    b.cylinder((0, 0, 0), 2.9, 0.3, DARK, 20, rough=0.7)


def helmet_parts(t, net, band):
    n = net / np.array((2.4, 2.8, 2.4)) - (0, 0, 0.8)
    q = net
    pick4 = lambda A: np.stack([A[:-1, :-1], A[:-1, 1:], A[1:, 1:], A[1:, :-1]], 2).reshape(-1, 3)
    i, j = np.mgrid[0:q.shape[0] - 1, 0:24]
    g = np.arange(i.size)[:, None] * 4
    t.add(pick4(q), pick4(n), np.concatenate([g + (0, 1, 2), g + (0, 2, 3)]), np.repeat(band(i, j).reshape(-1, 3), 4, 0), rough=0.16, coat=1.0)
    a = np.linspace(-PI / 2 - 1.12, -PI / 2 + 1.12, 13)
    out = lambda r, z: np.stack([r * np.cos(a), 1.18 * r * np.sin(a), 0 * a + z], 1)
    skin(t, [out(2.50, 1.62), out(2.56, 2.1), out(2.48, 2.75), out(2.28, 3.25)][::-1], GLASS, rough=0.05, coat=1.0)
    skin(t, [out(2.52, 1.42), out(2.60, 1.66)][::-1], DARK, rough=0.4)
    for s in (-1, 1):
        disc(t, np.array((s * 2.42, -0.35, 2.5)), np.array((s, 0, 0.0)), 0.42, STEEL, 10, metal=0.8, rough=0.3)
    for s in (-0.5, 0.5):
        t.box((s, -2.72, 0.75), (0.7, 0.35, 0.22), DARK, bottom=True)


def cup(b, z=0.0, h=5.4, n=18, color=GOLD, small=False):
    """A prize with two handles; h = its height"""
    k = h / 5.4
    if small:
        b.lathe((0, 0, z), [(q * k, u * k) for q, u in ((1.15, 0), (0.35, 0.8), (0.45, 1.6), (1.5, 2.8), (2.0, 5.4), (0.3, 3.2))], color, n, metal=1.0, rough=0.22)
        for s in (-1, 1):
            for p, q in (((1.7, 4.6), (2.7, 4.4)), ((2.7, 4.4), (2.3, 2.9)), ((2.3, 2.9), (1.3, 2.6))):
                b.bar((s * p[0] * k, 0, z + p[1] * k), (s * q[0] * k, 0, z + q[1] * k), 0.2 * k, color, 3, metal=1.0, rough=0.25)
        return
    b.lathe((0, 0, z), [(q * k, u * k) for q, u in ((1.15, 0), (1.1, 0.25), (0.45, 0.6), (0.30, 1.2), (0.45, 1.6), (0.95, 2.0), (1.55, 2.9), (1.75, 4.2), (1.95, 5.2), (2.05, 5.4), (1.9, 5.35), (1.6, 4.2), (0.2, 2.6))], color, n, metal=1.0, rough=0.22)
    b.lathe((0, 0, z), [(1.79 * k, 3.6 * k), (1.84 * k, 4.0 * k)], WHITE, n, rough=0.3)
    for s in (-1, 1):
        t = np.linspace(-1.35, 1.45, 7)
        q = [np.array((s * (1.55 + 1.15 * math.cos(v)) * k, 0, z + (3.7 + 1.05 * math.sin(v)) * k)) for v in t]
        for p, r in zip(q, q[1:]):
            b.bar(p, r, 0.17 * k, color, 5, metal=1.0, rough=0.25)


def trophy(b):
    b.box((0, 0, 0), (3.6, 3.6, 0.5), (0.05, 0.025, 0.015), 0.3, rough=0.25, coat=0.8)
    b.box((0, 0, 0.5), (2.9, 2.9, 1.5), (0.12, 0.05, 0.022), 0.3, taper=0.9, rough=0.25, coat=0.8)
    put(b, (0, 0, 0), rot(z=0.3), lambda t: t.quad([(-0.9, -1.45, 0.8), (0.9, -1.45, 0.8), (0.9, -1.40, 1.6), (-0.9, -1.40, 1.6)], GOLD, metal=1.0, rough=0.3))
    put(b, (0, 0, 2.0), rot(z=0.3), lambda t: cup(t, 0, 5.6))
    wreath(b, (0, 0, 0.45), 2.6, np.eye(3), 26)

def flag_stand(b):
    b.box((0, 0, 0), (3.5, 3.5, 0.45), DARK, rough=0.75, bottom=True)              # a flat square foot, it lies on the ground
    b.box((0, 0, 0.45), (2.75, 2.75, 0.30), SUN, rough=0.5)
    b.box((0, 0, 0.45), (2.5, 2.5, 2.75), BLUE, rough=0.35, coat=0.5, top=DARK, bottom=True)     # a straight stand
    b.box((0, 0, 2.35), (2.66, 2.66, 0.45), WHITE, rough=0.4, bottom=True)
    for x, y, a, h, c, st in ((-0.45, 0.1, 2.9, 8.3, (WHITE, DARK), 1), (0.1, -0.35, -0.75, 6.9, (SUN, SUN, SUN), 0), (0.45, 0.25, 0.35, 8.6, (TEAL, TEAL, TEAL), 0)):
        b.bar((x * 0.5, y * 0.5, 0.5), (x * 1.6, y * 1.6, h), 0.10, WOOD, 6)
        flag(b, x * 1.6, y * 1.6, 0, h, c, a, 0.27, st, base=False)
        b.ball((x * 1.6, y * 1.6, h), 0.2, GOLD, 5)


def megaphone(b):
    def draw(t):
        t.lathe((0, 0, 0), [(0.62, 0), (0.85, 0.3), (0.9, 2.1), (1.0, 2.2)], WHITE, 16, rough=0.35, coat=0.5)
        t.lathe((0, 0, 0), [(1.0, 2.2), (1.15, 3.2), (1.6, 4.4), (2.4, 5.5), (2.55, 5.55), (2.5, 5.75)], ORANGE, 18, rough=0.35, coat=0.6)
        t.lathe((0, 0, 0), [(2.42, 5.7), (1.5, 4.5), (0.9, 3.0)], (0.75, 0.75, 0.74), 18, rough=0.5)
        t.lathe((0, 0, 0), [(0.75, 3.6), (0.7, 4.5), (0.0, 4.8)], DARK, 12)
        disc(t, np.array((0, 0, 0.0)), np.array((0, 0, -1.0)), 0.62, DARK, 12)
        t.box((0, 1.55, 1.0), (0.7, 2.2, 0.8), DARK, bottom=True, rough=0.6)
        t.box((0, 1.4, 2.0), (0.3, 0.6, 0.4), RED, bottom=True)
        t.bar((-0.85, 0, 0.5), (-1.15, 0, 4.0), 0.08, DARK, 4)
    put(b, (2.4, 0.4, 2.55), np.array([(0.5, 0, -0.866), (-0.866, 0, -0.5), (0, -1.0, 0)]), draw)


def wrench(b):
    a = np.linspace(0.62, 2 * PI - 0.62, 13)
    jaw = lambda r, z: [(r * math.cos(q), r * math.sin(q) * 0.95, z) for q in a]
    def draw(t):
        c, k = (0.62, 0.64, 0.67), dict(metal=1.0, rough=0.24)
        for lo, hi, up in ((0.0, 0.8, 0),):
            skin(t, [jaw(1.05, hi), jaw(1.9, hi)], c, **k)
            skin(t, [jaw(1.9, hi), jaw(1.95, 0.4), jaw(1.9, lo)], c, **k)
            skin(t, [jaw(1.05, lo), jaw(1.05, hi)], c, **k)
        for e in (0, -1):
            q = [(r * math.cos(a[e]), r * math.sin(a[e]) * 0.95, z) for r, z in ((1.05, 0), (1.92, 0), (1.92, 0.8), (1.05, 0.8))]
            t.quad(q, c, **k)
        t.box((-5.0, 0, 0.12), (6.6, 1.1, 0.55), c, bottom=True, **k)
        t.box((-5.0, 0, 0.66), (5.0, 0.55, 0.05), (0.25, 0.26, 0.28), metal=0.6, rough=0.5)
        t.lathe((-9.0, 0, 0), [(0.75, 0.05), (1.45, 0.05), (1.5, 0.45), (1.45, 0.85), (0.75, 0.85), (0.75, 0.05)], c, 16, **k)
    put(b, (3.4, 0.2, 0.55), rot(y=-0.10, z=0.35), draw)
    b.lathe((-3.4, -3.6, 0), [(1.05, 0), (1.15, 0.12), (1.15, 1.0), (1.0, 1.15), (0.55, 1.15), (0.55, 0)], GOLD, 6, smooth=False, metal=1.0, rough=0.3)
    b.cylinder((-0.9, 2.2, 0), 0.9, 1.6, (0.55, 0.57, 0.6), 12, metal=1.0, rough=0.25)
    b.cylinder((-0.9, 2.2, 1.6), 0.5, 0.02, DARK, 6)


def barrier(b):
    side = np.array([(-1.35, 0), (-1.35, 0.7), (-0.75, 1.7), (-0.5, 4.0), (0.5, 4.0), (0.75, 1.7), (1.35, 0.7), (1.35, 0)])
    for x, turn, c in ((-2.95, 0.10, RED), (2.95, -0.12, WHITE)):
        def draw(t):
            skin(t, [[(e, y, z) for y, z in side] for e in (-2.75, 2.75)], c, rough=0.45, coat=0.3)
            for e in (-1, 1):
                t.add([(e * 2.75, y, z) for y, z in side], np.tile((e, 0.0, 0), (8, 1)), [(0, i, i + 1) for i in range(1, 7)], np.array(c) * 0.9, rough=0.5)
            for e in (-1.5, 1.5):
                t.box((e, -0.95, 0.0), (0.9, 1.1, 0.55), DARK)
            t.box((0, -0.70, 2.35), (4.6, 0.10, 1.15), (0.80, 0.78, 0.74) if c is RED else (0.66, 0.03, 0.02), bottom=True)
            t.cylinder((0, 0, 4.0), 0.4, 0.3, DARK, 9)
        put(b, (x, 0.0, 0), rot(z=turn), draw)
    b.cylinder((0, 0, 0.6), 0.32, 3.2, STEEL, 8, metal=0.8, rough=0.3)
    b.cylinder((0, 0, 3.8), 0.55, 0.3, SUN, 8)
    b.cylinder((-4.4, 0, 4.0), 0.5, 0.5, DARK, 9)                      # a warning lamp
    b.ball((-4.4, 0, 4.95), 0.62, (0.95, 0.42, 0.02), 10, rough=0.15, coat=1.0)


def extinguisher(b):
    b.lathe((0, 0, 0), [(1.35, 0), (1.45, 0.2), (1.45, 5.0), (1.2, 5.7), (0.5, 6.1), (0.42, 6.4)], RED, 18, rough=0.22, coat=0.9)
    a = np.linspace(-PI / 2 - 0.95, -PI / 2 + 0.95, 9)
    out = lambda z, r=1.48: np.stack([r * np.cos(a), r * np.sin(a), 0 * a + z], 1)
    skin(b, [out(2.0), out(4.3)], WHITE, rough=0.5)
    b.add([(-0.62, -1.56, 2.5), (0.62, -1.56, 2.5), (0.0, -1.56, 3.9)], np.tile((0, -1.0, 0), (3, 1)), [(0, 1, 2)], SUN)
    b.quad([(-0.12, -1.58, 2.75), (0.12, -1.58, 2.75), (0.12, -1.58, 3.4), (-0.12, -1.58, 3.4)], DARK)
    b.cylinder((0, 0, 6.3), 0.5, 0.8, DARK, 10, rough=0.4)
    b.box((0.75, 0, 7.0), (2.4, 0.6, 0.25), STEEL, bottom=True, metal=1.0, rough=0.3)
    put(b, (0.7, 0, 7.45), rot(y=-0.22), lambda t: t.box((0, 0, 0), (2.4, 0.6, 0.25), RED, bottom=True, rough=0.35))
    disc(b, np.array((0, -0.55, 6.75)), np.array((0, -1.0, 0.0)), 0.42, WHITE, 10)
    way = [np.array(q) for q in ((-0.4, 0, 6.8), (-1.5, -0.1, 6.9), (-2.2, -0.2, 6.0), (-2.2, -0.2, 4.0), (-1.95, -0.2, 2.6))]
    for p, q in zip(way, way[1:]):
        b.bar(p, q, 0.24, DARK, 7, rough=0.6)
    b.bar(way[-1], way[-1] + (0.1, 0, -1.6), 0.42, DARK, 9)
    b.lathe((0, 0, 0), [(1.7, 0), (1.7, 0.25), (1.4, 0.3)], DARK, 16)


def wheel_gun(b):
    way = [np.array((3.0 + 1.55 * math.cos(q) + 0.10 * q, 0.5 + 1.35 * math.sin(q), 0.25 + 0.075 * q)) for q in np.linspace(0, 11.5, 28)]
    for p, q in zip(way, way[1:]):
        b.bar(p, q, 0.24, ORANGE, 5, rough=0.45)
    def draw(t):
        t.lathe((0, 0, 0), [(0.0, 0), (0.95, 0.05), (1.15, 0.5), (1.15, 2.3), (0.95, 2.7), (0.7, 3.4), (0.55, 3.9)], RED, 14, rough=0.3, coat=0.7)
        t.lathe((0, 0, 0), [(1.18, 1.0), (1.18, 1.5)], WHITE, 14)
        t.lathe((0, 0, 3.9), [(0.55, 0), (0.62, 0.05), (0.62, 1.7), (0.42, 1.7), (0.4, 1.0)], STEEL, 10, metal=1.0, rough=0.25)
    put(b, (-0.6, -0.9, 4.0), rot(y=-PI / 2 - 0.05, z=0.25), draw)
    b.bar((-1.35, -1.1, 3.6), (-0.95, -1.0, 0.75), 0.55, DARK, 9, rough=0.6)
    b.lathe((-0.95, -1.0, 0), [(0.95, 0), (0.95, 0.35), (0.7, 0.8), (0.0, 0.85)], DARK, 12, rough=0.5)
    b.bar((-2.0, -1.25, 3.3), (-1.95, -1.25, 2.5), 0.17, STEEL, 5, metal=1.0)
    b.bar((-0.2, -0.95, 0.35), way[0], 0.24, ORANGE, 6, rough=0.45)


def stopwatch(b):
    def draw(t):
        t.lathe((0, 0, -0.7), [(2.2, 0), (2.7, 0.25), (2.75, 0.7), (2.7, 1.15), (2.35, 1.4)], (0.60, 0.62, 0.65), 24, metal=1.0, rough=0.2)
        disc(t, np.array((0, 0, -0.7)), np.array((0, 0, -1.0)), 2.2, STEEL, 20, metal=1.0)
        disc(t, np.array((0, 0, 0.62)), np.array((0, 0, 1.0)), 2.36, (0.80, 0.79, 0.76), 24, rough=0.25, coat=1.0)
        for k in range(12):
            q = k * PI / 6
            t.quad([(math.cos(q) * r - math.sin(q) * w, math.sin(q) * r + math.cos(q) * w, 0.66) for r, w in ((1.65 if k % 3 else 1.45, -0.09), (2.1, -0.09), (2.1, 0.09), (1.65 if k % 3 else 1.45, 0.09))], DARK)
        a = np.linspace(PI / 2 - 1.05, PI / 2, 7)
        t.add(np.vstack([[(0, 0, 0.65)], np.stack([1.4 * np.cos(a), 1.4 * np.sin(a), 0 * a + 0.65], 1)]), np.tile((0, 0, 1.0), (8, 1)), [(0, i, i + 1) for i in range(1, 7)], ORANGE)
        t.quad([(-0.08, -0.4, 0.72), (0.08, -0.4, 0.72), (0.05, 1.9, 0.72), (-0.05, 1.9, 0.72)], RED)
        disc(t, np.array((0, 0, 0.75)), np.array((0, 0, 1.0)), 0.22, RED, 8)
        t.bar((0, 2.6, 0), (0, 3.3, 0), 0.38, STEEL, 8, metal=1.0, rough=0.25)
        t.bar((0, 3.3, 0), (0, 3.9, 0), 0.62, RED, 10, rough=0.35)
        disc(t, np.array((0, 3.9, 0)), np.array((0, 1.0, 0)), 0.62, RED, 10)
        for s in (-1, 1):
            t.bar((s * 1.8, 1.9, 0), (s * 2.25, 2.4, 0), 0.32, STEEL, 7, metal=1.0, rough=0.25)
    put(b, (0, -0.4, 2.62), rot(x=1.16), draw)
    b.bar((0, 0.5, 2.9), (0, 3.1, 0.15), 0.2, DARK, 5)                 # its foot
    way = [np.array(q, float) for q in ((0, -0.1, 6.3), (1.3, 0.9, 5.2), (2.8, 1.8, 2.2), (3.6, 1.5, 0.2), (4.6, 0.2, 0.15), (4.3, -1.3, 0.15), (3.2, -1.2, 0.15))]
    for p, q in zip(way, way[1:]):
        b.bar(p, q, 0.13, BLUE, 5)


def pit_board(b):
    for s in (-1, 1):
        y = 1.7 * s
        b.bar((-2.5, y, 0), (-2.5, 0.1 * s, 8.2), 0.17, STEEL, 5, metal=0.8)
        b.bar((2.5, y, 0), (2.5, 0.1 * s, 8.2), 0.17, STEEL, 5, metal=0.8)
    lean = lambda z: -1.7 + 1.6 * z / 8.2 - 0.2
    f = lambda x0, x1, z0, z1, c, e=0.0: b.quad([(x0, lean(z0) - e, z0), (x1, lean(z0) - e, z0), (x1, lean(z1) - e, z1), (x0, lean(z1) - e, z1)], c, rough=0.6)
    f(-2.9, 2.9, 1.3, 7.9, DARK)
    squares(b, 0, lean(6.4) - 0.06, 6.4, 5.8, 1.5, 8, 2, lean(7.9) - lean(6.4))
    c, e = SUN, 0.08
    f(-0.45, 0.45, 1.8, 4.2, c, e)                                       # an arrow that says: go
    b.add([(-1.5, lean(4.2) - e, 4.2), (1.5, lean(4.2) - e, 4.2), (0, lean(5.9) - e, 5.9)], np.tile((0, -1.0, 0.2), (3, 1)), [(0, 1, 2)], c)
    for s in (-1, 1):
        f(s * 2.2 - 0.3, s * 2.2 + 0.3, 1.8, 5.8, WHITE, e)
    g = lambda x0, x1, z0, z1, c, e=0.0: b.quad([(x0, 0.2 - lean(z0) - 0.2 + e, z0), (x1, 0.2 - lean(z0) - 0.2 + e, z0), (x1, 0.2 - lean(z1) - 0.2 + e, z1), (x0, 0.2 - lean(z1) - 0.2 + e, z1)], c, rough=0.6)
    g(-2.9, 2.9, 1.3, 7.9, BLUE)                                         # its back: a row of squares and an arrow, too
    for k in range(6):
        g(-2.9 + 5.8 / 6 * k, -2.9 + 5.8 / 6 * (k + 1), 7.0, 7.9, (WHITE, DARK)[k % 2], 0.08)
    g(-0.45, 0.45, 1.8, 4.2, WHITE, 0.08)
    b.add([(u, 0.08 - lean(z), z) for u, z in ((-1.5, 4.2), (1.5, 4.2), (0, 5.9))], np.tile((0, 1.0, 0.2), (3, 1)), [(0, 1, 2)], WHITE)
    b.box((0, 0, 8.0), (5.8, 0.6, 0.35), SUN, bottom=True)


def cool_box(b):
    b.box((0, 0, 0.2), (6.4, 4.0, 3.4), TEAL, rough=0.4, coat=0.4, taper=1.05, bottom=True)
    b.box((0, 0, 3.6), (6.9, 4.4, 0.4), WHITE, rough=0.5, bottom=True)
    b.box((0, 0, 3.9), (6.2, 3.8, 0.15), (0.62, 0.74, 0.80), rough=0.3)
    for i in range(16):
        x, y = b.rng.uniform(-2.7, 2.7), b.rng.uniform(-1.5, 1.5)
        b.box((x, y, 3.9), (0.8, 0.8, b.rng.uniform(0.3, 0.6)), (0.70, 0.84, 0.90), b.rng.uniform(0, 1.5), rough=0.08, coat=1.0)
    for x, y, c, lean in ((-2.0, 0.5, ORANGE, 0.2), (-0.8, -0.6, SUN, -0.1), (0.5, 0.4, RED, 0.15), (1.8, -0.4, BLUE, -0.25)):
        put(b, (x, y, 3.6), rot(y=lean, x=0.1), lambda t: (t.lathe((0, 0, 0), [(0.55, 0), (0.55, 2.3), (0.22, 3.1), (0.22, 3.7)], c, 9, rough=0.12, coat=1.0), t.cylinder((0, 0, 3.6), 0.3, 0.35, WHITE, 7)))
    put(b, (0, 3.3, 0.0), rot(x=-0.42), lambda t: t.box((0, 0, 0), (6.9, 0.6, 4.3), WHITE, rough=0.5, bottom=True))
    b.bar((-2.4, -2.45, 2.7), (2.4, -2.45, 2.7), 0.18, WHITE, 5)
    for s in (-1, 1):
        b.bar((2.4 * s, -2.45, 2.7), (2.4 * s, -2.0, 2.7), 0.18, WHITE, 5)
    b.lathe((4.9, -1.6, 0), [(0.5, 0), (0.55, 1.9), (0.5, 2.0)], RED, 10, rough=0.3, metal=0.4)
    disc(b, np.array((4.9, -1.6, 2.0)), np.array((0, 0, 1.0)), 0.5, STEEL, 10, metal=1.0)


def bubbly(b):
    glass = (0.018, 0.075, 0.030)
    b.lathe((0, 0, 0), [(1.55, 0), (1.65, 0.3), (1.65, 3.8), (1.35, 4.9), (0.62, 6.0), (0.55, 7.6)], glass, 18, rough=0.1, coat=1.0)
    b.lathe((0, 0, 0), [(0.72, 5.9), (0.60, 7.0), (0.68, 7.7), (0.70, 8.4), (0.0, 8.7)], GOLD, 12, metal=1.0, rough=0.35)
    a = np.linspace(-PI / 2 - 1.2, -PI / 2 + 1.2, 9)
    out = lambda z, r=1.69: np.stack([r * np.cos(a), r * np.sin(a), 0 * a + z], 1)
    skin(b, [out(1.1), out(1.4), out(2.9), out(3.2)], rows(GOLD, WHITE, GOLD), rough=0.5)
    wreath(b, (3.0, -1.35, 2.35), 2.0, rot(x=1.15), 30)               # it leans on the bottle
    b.quad([(2.5, -2.45, 0.05), (3.0, -2.45, 0.05), (3.15, -2.3, 1.0), (2.75, -2.3, 1.0)], RED)
    b.quad([(3.0, -2.45, 0.05), (3.6, -2.45, 0.05), (3.35, -2.3, 1.0), (2.95, -2.3, 1.0)], np.array(RED) * 0.8)


def car(b, x, y, z, turn, color, size=1.7):
    """A parked car with whole wheels"""
    def draw(t):
        t.toy_car((0, 0, 0), 0, color)
        for u in (-2.3, 2.35):
            for s in (-1, 1):
                disc(t, np.array((u, s * 1.63, 0.72)), np.array((0, s, 0.0)), 0.71, RUBBER, 12)
                disc(t, np.array((u, s * 1.66, 0.72)), np.array((0, s, 0.0)), 0.42, (0.55, 0.56, 0.58), 10, rough=0.3, metal=0.6)
    put(b, (x, y, z), rot(z=turn), draw, size)


# ---- row 1: crews, stalls and fans
def posts(b, way, rope=RED, h=2.6):
    """Golden posts with a rope between them"""
    for x, y in way:
        b.lathe((x, y, 0), [(0.62, 0), (0.15, 0.35), (0.13, h)], GOLD, 6, metal=1.0, rough=0.25)
        b.ball((x, y, h), 0.28, GOLD, 5, metal=1.0, rough=0.25)
    for p, q in zip(way, way[1:]):
        t = np.linspace(0, 1, 5)
        d = [np.array((p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u, h - 0.2 - 3.0 * u * (1 - u))) for u in t]
        for a, c in zip(d, d[1:]):
            b.bar(a, c, 0.15, rope, 4, rough=0.8)


def show_wall(b, lamps):
    """The bent wall behind the show car: panels with joints, squares, the outline of a car, and the light of its lamps"""
    n = 24
    spot = lambda t, z, r=12.2: np.array((r * math.cos(t), 1.2 + r * 0.82 * math.sin(t), z * (0.72 + 0.28 * math.sin(t))))
    T, Z = np.linspace(PI - 0.45, 0.45, n + 1), np.array((0, 1.2, 2.6, 5.0, 7.5, 10.0, 12.4, 13.7, 15.0, 16.6))
    P3 = np.array([[spot(t, z) for t in T] for z in Z])
    def light(t, z):                                                     # pools under the lamps, wider and weaker further down
        d = (16.0 - z) / 16
        return sum(math.exp(-((t - q) / (0.10 + 0.20 * d)) ** 2) for q in lamps) * max(0.0, 1.0 - 0.95 * d)
    G = np.array([[light(t, z) for t in T] for z in Z])[..., None]
    i, j = np.mgrid[0:len(Z) - 1, 0:n]
    two = lambda k: np.where(((i + j) % 2 == k)[..., None], np.array(DARK), np.array(WHITE))
    base = np.where((i == 0)[..., None], np.array(SUN), np.where((i == 1)[..., None], np.array(NAVY), np.where((i == 8)[..., None], np.array(SUN), np.where((i > 5)[..., None], two(0), np.where((j // 4 % 2 == 0)[..., None], np.array(BLUE), np.array(BLUE) * 0.72)))))
    glow = np.stack([G[:-1, :-1], G[:-1, 1:], G[1:, 1:], G[1:, :-1]], 2)
    c = base[:, :, None] * (0.85 + 0.75 * glow) + np.array((0.16, 0.15, 0.11)) * glow * (i < 6)[..., None, None]
    skin(b, P3, np.clip(c, 0, 1).reshape(-1, 3), rough=0.45, coat=0.3, shade=0.95)
    for t in T[4:-1:4]:                                                  # joints between the panels, with screws
        b.quad([spot(t + 0.012, 2.6, 12.12), spot(t - 0.012, 2.6, 12.12), spot(t - 0.012, 12.4, 12.12), spot(t + 0.012, 12.4, 12.12)], (0.010, 0.018, 0.05))
    b.bar(spot(T[0], 0), spot(T[0], 16.6), 0.35, STEEL, 6, metal=0.7, rough=0.3)
    b.bar(spot(T[-1], 0), spot(T[-1], 16.6), 0.35, STEEL, 6, metal=0.7, rough=0.3)
    at = lambda u, z: spot(PI / 2 - u / 11.0, z, 12.04)
    def line(q, w=0.26):
        for (u0, z0), (u1, z1) in zip(q, q[1:]):
            m = math.hypot(u1 - u0, z1 - z0)
            x, y = (u1 - u0) / m * w / 2, (z1 - z0) / m * w / 2
            b.quad([at(u0 - x + y, z0 - y - x), at(u1 + x + y, z1 + y - x), at(u1 + x - y, z1 + y + x), at(u0 - x - y, z0 - y + x)], WHITE, rough=0.5, shade=1.0)
    line([(-5.0, 7.7), (-7.6, 7.9), (-7.8, 9.6), (-5.6, 10.0), (-3.2, 11.7), (0.6, 11.8), (3.0, 10.0), (6.6, 9.4), (7.6, 8.4), (7.4, 7.7), (5.7, 7.7)])      # the outline of a car
    line([(-2.3, 7.7), (3.0, 7.7)])
    line([(-3.9, 10.1), (-2.8, 11.1), (0.3, 11.2), (1.9, 10.1), (-3.9, 10.1)], 0.18)
    for u in (-3.65, 4.35):
        line([(u + 1.15 * math.cos(k * PI / 5), 7.7 + 1.15 * math.sin(k * PI / 5)) for k in range(11)])


def show_car(b):
    b.lathe((0, 0, 0), [(11.6, 0), (11.6, 0.7), (11.2, 0.9)], DARK, 32, rough=0.4)
    a = np.linspace(0, 2 * PI, 41)
    ring = lambda r, z: np.stack([r * np.cos(a), r * np.sin(a), 0 * a + z], 1)
    skin(b, [ring(10.6, 0.8), ring(10.6, 2.1)][::-1], lambda i, j: np.where((j % 2 == 0)[..., None], np.array(WHITE), np.array(DARK)), rough=0.4)
    b.lathe((0, 0, 2.1), [(10.8, -0.15), (10.8, 0.15), (10.5, 0.25), (0, 0.26)], (0.62, 0.63, 0.65), 32, rough=0.25, coat=0.6)
    P.racer(b, (0.3, -0.8, 2.36), -0.50, ORANGE, BLUE, 1.75)
    t = np.linspace(0.45, PI - 0.45, 13)                                 # a bent wall behind it
    f = lambda r, z: np.stack([r * np.cos(t), 1.2 + r * 0.82 * np.sin(t), 0 * t + z * (0.72 + 0.28 * np.sin(t))], 1)
    lamps = [0.75 + i * (PI - 1.5) / 4 for i in range(5)]
    show_wall(b, lamps)
    skin(b, [f(12.7, 0), f(12.7, 16.4)], (0.3, 0.31, 0.33), rough=0.7)
    for q in lamps:                                                      # lamps on its edge
        p = np.array((12.2 * math.cos(q), 1.2 + 10 * math.sin(q), 16.4 * (0.72 + 0.28 * math.sin(q))))
        b.bar(p, p + (0, -2.4, 1.0), 0.12, DARK, 4)
        b.box(p + (0, -2.6, 0.7), (1.1, 1.0, 0.6), (3.0, 2.7, 2.0), 0, bottom=True, pattern=255)
    posts(b, [(-11.5, -8.6), (-6.0, -11.6), (0, -12.4), (6.0, -11.6), (11.5, -8.6)])


def tyre_change(b):
    patch(b, 34, 24, (0.13, 0.135, 0.145), 0.2, corner=12, edge=SUN)
    P.racer(b, (0, -2.6, 1.05), 0.10, RED, WHITE, 1.65)
    for x in (-7.4, 8.4):                                                # it stands on jacks
        b.box((x, -2.6 + x * 0.1, 0.2), (1.8, 2.6, 0.4), SUN, 0.1)
        b.bar((x, -2.6 + x * 0.1, 0.4), (x, -2.6 + x * 0.1, 1.7), 0.35, STEEL, 6, metal=1.0)
    for x, y, turn, c in ((6.6, -8.6, PI / 2 + 0.25, SUN), (-5.4, -8.8, PI / 2 - 0.2, SUN)):
        h = guy(b, x, y, 0.2, RED, RED, turn, "fwd", 4.8, WHITE, "helmet")
        m = (h[0] + h[1]) / 2 + 0.75 * np.array((math.cos(turn), math.sin(turn), 0))
        wheel(b, m, (math.cos(turn), math.sin(turn), 0.0), 1.55, 1.3, c, 10)
    h = guy(b, 12.8, -2.0, 0.2, RED, RED, PI, "one", 5.0, WHITE, "helmet")
    b.bar(h[1] - (0, 0, 0.6), h[1] + (0, 0, 1.4), 0.10, DARK, 4)      # he shows when it may go
    b.lathe(h[1] + (0, 0.0, 1.3), [(0.0, 0), (1.2, 0.1), (1.2, 0.3), (0, 0.4)], ORANGE, 10)
    for x in (-15, 15):                                                  # a bridge with the hoses
        b.box((x, 8.6, 0.2), (2.4, 2.8, 0.7), DARK)
        b.bar((x, 8.6, 0.6), (x, 8.6, 16.4), 0.5, WHITE, 6, rough=0.4)
    b.box((0, 8.6, 15.6), (33, 1.8, 2.8), WHITE, bottom=True, rough=0.4)
    sheet(b, (-16.5, 7.6), (16.5, 7.6), 15.7, 18.3, 6)
    for x in (-8, 0, 8):
        b.box((x, 7.0, 15.0), (5.0, 1.0, 0.5), (3.0, 2.9, 2.6), bottom=True, pattern=255)
    for x, c in ((-11.5, ORANGE), (11.5, TEAL)):
        way = [np.array(q, float) for q in ((x - 1.6, 7.6, 15.2), (x - 1.3, 7.6, 11.4), (x - 0.5, 7.6, 9.6), (x + 0.5, 7.6, 9.6), (x + 1.3, 7.6, 11.4), (x + 1.6, 7.6, 15.2))]
        for p, q in zip(way, way[1:]):
            b.bar(p, q, 0.24, c, 4)
    b.box((0, 9.0, 1.0), (15, 1.4, 0.4), STEEL, bottom=True, metal=0.7)  # spare wheels on a shelf
    for k in range(2):
        wheel(b, (-1.9 + 3.8 * k, 8.4, 2.95), (0, -1, 0), 1.6, 1.7, (SUN, WHITE)[k % 2], 8)
    for x in (-7, 7):
        b.box((x, 9.0, 0.2), (0.5, 1.6, 4.6), DARK)


def podium(b):
    patch(b, 36, 21, (0.42, 0.035, 0.030), 0.25, corner=9, edge=GOLD, pattern=3)
    b.box((0, 7.6, 0), (33, 1.2, 17.5), NAVY, rough=0.5)
    b.quad([(-16.2, 6.95, 4), (16.2, 6.95, 4), (16.2, 6.95, 10), (-16.2, 6.95, 13)], BLUE, rough=0.4, shade=0.95)
    b.quad([(-16.2, 6.90, 13.0), (16.2, 6.90, 10.0), (16.2, 6.90, 11.0), (-16.2, 6.90, 14.0)], SUN, rough=0.4, shade=0.95)
    squares(b, 0, 6.92, 14.6, 33, 2.8, 24, 2)
    b.box((0, 7.4, 17.5), (34, 2.2, 0.8), SUN, bottom=True, rough=0.4)
    for x in (-16.6, 16.6):
        b.box((x, 7.4, 0), (1.2, 2.2, 18.3), WHITE, rough=0.4)
    for x, z, n, c in ((0, 5.2, 1, GOLD), (-8.2, 3.7, 2, (0.60, 0.62, 0.65)), (8.2, 2.5, 3, (0.50, 0.24, 0.09))):
        b.box((x, 0.5, 0.2), (8, 7.2, z), WHITE, rough=0.35, coat=0.4)
        b.box((x, 0.5, z), (8.1, 7.3, 0.35), c, rough=0.35, metal=0.8, bottom=True)
        m = b.n
        segments(b, x, -3.2, 0.75 + (z - 2.5) * 0.35, 1.5 + (z - 2.5) * 0.3, n, DARK)
        for v in b.v[-7:]:
            if v["stuff"][0, 2] == 255:
                v["stuff"][:, 2] = 0
        h = guy(b, x, 0.6, z + 0.35, dict(zip((1, 2, 3), (ORANGE, TEAL, RED)))[n], dict(zip((1, 2, 3), (ORANGE, WHITE, WHITE)))[n], FRONT + 0.1 * (n - 2), "up" if n == 1 else "one", 5.6, head="hair")
        k = {1: 2.6, 2: 2.1, 3: 1.9}[n]
        put(b, (h[0] + h[1]) / 2 - (0, 0, 0.2) if n == 1 else h[1] - (0, 0, 0.3), np.eye(3), lambda t: cup(t, 0, k * 1.25, 8, c, True))
    for x in (-14.2, 14.2):
        b.lathe((x, -1, 0.2), [(1.4, 0), (1.9, 2.2), (2.0, 2.4)], WHITE, 10, rough=0.5)
        bush(b, x, -1, 2.3, LEAF[1], 2.0, 0.9)
    for x, c, st in ((-14.5, (WHITE, DARK), 1), (14.0, (TEAL, WHITE, TEAL), 0)):
        flag(b, x, 7.4, 18.0, 5.6, c, 0.1 if x < 0 else PI - 0.1, 0.30, st)


def food_truck(b):
    c, d = TEAL, CREAM
    b.box((-1.5, 1, 1.6), (23, 9.5, 5.2), c, rough=0.3, coat=0.7, bottom=True)
    b.box((-1.5, 1, 6.8), (23, 9.5, 6.2), d, rough=0.35, coat=0.6)
    t = np.linspace(0, PI, 9)                                            # a round roof
    arc = lambda x: np.stack([0 * t + x, 1 - 4.9 * np.cos(t), 13.0 + 1.5 * np.sin(t)], 1)
    skin(b, [arc(-13.2), arc(10.2)][::-1], WHITE, rough=0.35, coat=0.6, shade=1.0)
    for x, n in ((-13.2, -1), (10.2, 1)):
        b.add(arc(x), np.tile((n, 0, 0.0), (9, 1)), [(0, i, i + 1) for i in range(1, 8)], WHITE)
    side = np.array([(10, 1.6), (15.6, 1.6), (16.0, 5.2), (14.6, 6.4), (12.4, 11.2), (10, 11.6)])
    skin(b, [[(x, y, z) for x, z in side] for y in (-3.6, 5.6)], c, rough=0.3, coat=0.7)
    for y, n in ((-3.6, -1), (5.6, 1)):
        b.add([(x, y, z) for x, z in side], np.tile((0, n, 0.0), (6, 1)), [(0, i, i + 1) for i in range(1, 5)], c, rough=0.3, coat=0.7)
    b.quad([(10.8, -3.72, 6.4), (13.8, -3.72, 6.4), (12.3, -3.72, 10.2), (10.8, -3.72, 10.2)], GLASS, rough=0.08, coat=1.0)
    b.quad([(14.75, -2.9, 6.5), (14.75, 4.9, 6.5), (12.75, 4.7, 10.7), (12.75, -2.7, 10.7)], GLASS, rough=0.08, coat=1.0)
    b.ball((15.9, -2.6, 4.2), 0.6, (0.9, 0.85, 0.7), 7, rough=0.1, coat=1.0)
    b.box((1.5, 1, 1.0), (30.5, 8.6, 0.7), DARK, bottom=True)
    for x in (-8.5, 12.4):
        for y in (-3.4, 5.4):
            wheel(b, (x, y, 1.75), (0, -1 if y < 0 else 1, 0), 1.75, 1.3, WHITE, 12)
    b.quad([(-9.5, -3.82, 6.6), (6.5, -3.82, 6.6), (6.5, -3.82, 11.6), (-9.5, -3.82, 11.6)], (0.16, 0.09, 0.05), rough=0.8)      # the open side
    b.box((-1.5, -3.80, 10.9), (14, 0.2, 0.5), (2.6, 1.9, 1.0), bottom=True, pattern=255)
    guy(b, -4.5, -4.3, 4.9, WHITE, WHITE, FRONT, "fwd", 5.2, RED, legs=False)
    for x, q in ((-8.4, RED), (-7.4, SUN), (1.2, ORANGE), (2.3, SUN), (3.4, RED), (4.8, LEAF[1])):
        b.cylinder((x, -4.6, 7.0), 0.36, 1.3, q, 6, rough=0.2, coat=0.6)
    b.box((-1.5, -4.7, 6.4), (17.4, 2.0, 0.5), WHITE, bottom=True, rough=0.4)
    awning(b, -10.6, 7.6, -3.8, 12.9, 4.6, 1.5, RED, WHITE, 12)
    for x in (-10.4, 7.4):
        b.bar((x, -3.8, 9.4), (x, -8.3, 11.5), 0.12, STEEL, 4)
    burger = [((2.2, 0), (2.6, 0.3), (2.6, 0.9), (2.4, 1.1)), ((2.7, 1.05), (2.85, 1.4), (2.6, 1.7)), ((2.75, 1.65), (3.0, 1.8), (2.6, 2.0)), ((2.55, 1.95), (2.6, 2.5), (2.2, 3.4), (1.2, 4.0), (0, 4.2))]
    for q, k in zip(burger, ((0.62, 0.33, 0.10), (0.13, 0.055, 0.025), (0.22, 0.42, 0.04), (0.66, 0.34, 0.10))):
        b.lathe((-7.5, 0.6, 14.4), q, k, 16, rough=0.45, coat=0.3)
    b.box((-7.5, 0.6, 16.15), (4.3, 4.3, 0.14), SUN, 0.5, bottom=True)
    b.quad([(-12.3, -3.86, 2.6), (-10.2, -3.86, 2.6), (-10.2, -3.86, 6.2), (-12.3, -3.86, 6.2)], SUN)
    guy(b, 1.0, -9.0, 0, BLUE, JEANS, PI / 2 + 0.2, "fwd", 5.2)
    guy(b, 4.4, -10.0, 0, SUN, KHAKI, PI / 2 + 0.5, "hip", 3.8, RED)
    b.box((-12.4, -8.0, 0), (3.4, 0.4, 5.0), DARK, -0.25, taper=0.96)
    for k in range(3):
        put(b, (-12.4, -8.0, 0), rot(z=-0.25), lambda t: t.box((0, -0.26, 1.3 + 1.1 * k), (2.4, 0.1, 0.4), (WHITE, SUN, WHITE)[k], bottom=True))


def scoreboard(b):
    lawn(b, 34, 17, 0.35, wild=0.08)
    for x in (-11.5, 11.5):
        b.box((x, 1, 0), (5, 5, 1.0), STONE, pattern=3)
        P.truss(b, (x, 1, 0.8), (x, 1, 9.4), 2.6, WHITE, 3)
    b.box((0, 1, 8.8), (36, 3.0, 13.6), DARK, bottom=True, rough=0.45)
    b.box((0, 0.8, 22.4), (37.5, 4.0, 1.3), RED, bottom=True, rough=0.4)
    b.box((0, 0.8, 7.9), (37.5, 4.0, 1.0), RED, bottom=True, rough=0.4)
    f = -0.56
    for k in range(4):
        z, (one, two) = 19.0 - 3.15 * k, ((ORANGE, WHITE), (BLUE, SUN), (TEAL, WHITE), (WHITE, RED))[k]
        b.quad([(-17, f, z - 0.35), (17, f, z - 0.35), (17, f, z + 2.45), (-17, f, z + 2.45)], (0.05, 0.055, 0.065) if k % 2 else (0.022, 0.024, 0.028), rough=0.4)
        segments(b, -15.2, f - 0.05, z, 2.1, k + 1, (1.9, 1.75, 1.4))
        skin(b, [[(x, f - 0.05, z + q) for x in (-13.0, -10.6, -8.2)] for q in (0.0, 1.05, 2.1)], lambda i, j: np.where(((i + j) % 2 == 0)[..., None], np.array(one), np.array(two)))
        x = -4.6
        for q in ("1:042", "1:047", "1:051", "1:063")[k]:
            if q == ":":
                x += 0.7
                for u in (0.5, 1.4):
                    b.quad([(x - 1.0, f - 0.05, z + u - 0.2), (x - 0.6, f - 0.05, z + u - 0.2), (x - 0.6, f - 0.05, z + u + 0.2), (x - 1.0, f - 0.05, z + u + 0.2)], (2.2, 1.15, 0.12), pattern=255)
                continue
            segments(b, x, f - 0.05, z, 2.1, q, (2.2, 1.15, 0.12))
            x += 2.0
        up = k in (1, 3)                                                 # better or worse than before
        q = [(9.0, z + 0.3), (11.0, z + 0.3), (10.0, z + 1.9)] if up else [(9.0, z + 1.7), (11.0, z + 1.7), (10.0, z + 0.1)]
        b.add([(u, f - 0.05, v) for u, v in q], np.tile((0, -1.0, 0), (3, 1)), [(0, 1, 2)], (0.7, 1.5, 0.35) if up else (1.6, 1.0, 0.2), pattern=255)
        b.quad([(12.6, f - 0.05, z + 0.7), (15.8 - 0.5 * k, f - 0.05, z + 0.7), (15.8 - 0.5 * k, f - 0.05, z + 1.4), (12.6, f - 0.05, z + 1.4)], (1.4, 1.4, 1.3), pattern=255)
    for x, r in ((-13.5, 1.7), (-9.6, 1.3), (9.4, 1.5), (13.0, 1.9)):
        flowers(b, x, -4.0, r, (SUN, WHITE, RED), 0.3, 8)
    guy(b, -2.4, -4.6, 0.3, ORANGE, JEANS, PI / 2 - 0.1, "hip", 5.0)
    guy(b, 1.2, -4.8, 0.3, BLUE, KHAKI, PI / 2 + 0.3, "one", 4.9, SUN)
    b.box((0, 1.4, 23.6), (4, 1.6, 0.3), DARK)


def marshal(b):
    lawn(b, 25, 18, 0.35, wild=0.12)
    c = ORANGE
    for x in (-4.6, 4.6):
        for y in (-1.5, 6):
            b.bar((x * 1.15, y * 1.1, 0), (x, y, 7.2), 0.38, WOOD, 6, rough=0.8)
        b.bar((x * 1.1, -1.6, 1.4), (x, 6, 6.4), 0.2, WOOD, 4)
    b.box((0, 2.2, 7.0), (12, 10.4, 0.6), WOOD, bottom=True, rough=0.8, pattern=3)
    b.box((0, 4.6, 7.6), (8.6, 4.8, 8.0), c, rough=0.5)
    b.quad([(-3.4, 2.14, 10.2), (0.7, 2.14, 10.2), (0.7, 2.14, 14.0), (-3.4, 2.14, 14.0)], GLASS, rough=0.08, coat=1.0)
    b.quad([(1.6, 2.14, 7.7), (3.8, 2.14, 7.7), (3.8, 2.14, 14.0), (1.6, 2.14, 14.0)], WHITE, rough=0.6)
    b.box((0, 4.2, 15.6), (10.6, 7.4, 0.7), WHITE, bottom=True, rough=0.5)
    b.box((0, 0.6, 15.75), (10.7, 0.3, 0.9), DARK, bottom=True)
    for z in (9.2, 10.6):                                                # a railing
        b.bar((-5.8, -2.8, z), (5.8, -2.8, z), 0.15, WHITE, 4)
        for x in (-5.8, 5.8):
            b.bar((x, -2.8, z), (x, 7.2, z), 0.15, WHITE, 4)
    for x in np.linspace(-5.8, 5.8, 5):
        b.bar((x, -2.8, 7.5), (x, -2.8, 10.7), 0.16, WHITE, 4)
    sheet(b, (-5.8, -2.95), (5.8, -2.95), 7.5, 9.1, 4)
    h = guy(b, -2.2, -1.2, 7.6, c, WHITE, FRONT - 0.2, "one", 5.2, WHITE)
    b.bar(h[1] - (0, 0, 0.8), h[1] + (-0.9, -0.3, 4.6), 0.12, WOOD, 5)
    flag(b, h[1][0] - 0.9, h[1][1] - 0.3, 0, h[1][2] + 4.7, (SUN, SUN, SUN), PI - 0.15, 0.36, 0, base=False)
    guy(b, 3.0, -1.0, 7.6, c, WHITE, FRONT + 0.4, "hip", 5.0, WHITE)
    for k in range(8):                                                   # a ladder
        b.bar((6.6, 1.2, 0.9 * k + 0.6), (6.6, 3.4, 0.9 * k + 0.6), 0.12, STEEL, 4)
    for y in (1.2, 3.4):
        b.bar((6.6, y, 0), (6.6, y, 10.6), 0.17, STEEL, 5)
    b.bar((3.6, 6.4, 16), (3.6, 6.4, 23.0), 0.14, STEEL, 5)
    for z in (19.0, 20.6, 22.0):
        b.bar((2.4, 6.4, z), (4.8, 6.4, z), 0.09, STEEL, 4)
    b.cylinder((-2.6, 5.4, 16.3), 0.9, 1.0, DARK, 9)
    b.ball((-2.6, 5.4, 17.8), 1.1, (0.95, 0.42, 0.02), 9, rough=0.15, coat=1.0)
    for k, (x, y) in enumerate(((-8.8, -5.0), (-5.4, -6.2), (-1.9, -6.6), (1.7, -6.6), (5.2, -6.0))):
        stack(b, x, y, 1.75, 2 + (k % 2 == 0), (RED, WHITE)[k % 2])


def stack(b, x, y, r, high, color, n=9):
    """Tyres on top of each other"""
    w, line = r * 0.68, []
    for i in range(high):
        line += [(r * 0.80, i * w), (r, (i + 0.26) * w), (r, (i + 0.74) * w)]
    b.lathe((x, y, 0), line + [(r * 0.80, high * w)], color, n, rough=0.6)
    b.lathe((x, y, high * w), [(r * 0.84, 0), (r * 0.5, 0)], np.array(color) * 0.75, n)
    disc(b, np.array((x, y, high * w - 0.3)), np.array((0, 0, 1.0)), r * 0.55, (0.012, 0.012, 0.012), n)


def fuel(b):
    patch(b, 36, 23, PAVE, 0.35, corner=9, edge=(0.6, 0.6, 0.58), pattern=3)
    for x in (-10, 10):
        b.box((x, 3, 0.3), (2.0, 2.4, 13.4), WHITE, rough=0.4)
        b.box((x, 1.7, 0.3), (1.2, 0.3, 13.0), RED, rough=0.4)
    a = np.linspace(0, 2 * PI, 33)
    r = (np.abs(np.cos(a)) ** 7 + np.abs(np.sin(a)) ** 7) ** (-1 / 7)
    ring = lambda k, z: np.stack([16.6 * k * r * np.cos(a), 1.5 + 9.0 * k * r * np.sin(a), 0 * a + z], 1)
    skin(b, [ring(0.94, 13.6), ring(1.0, 14.2), ring(1.0, 15.0), ring(1.0, 15.9), ring(1.0, 16.7), ring(0.96, 17.1)], lambda i, j: np.array([WHITE, WHITE, RED, WHITE, WHITE])[i], rough=0.35, coat=0.5, shade=0.97)
    b.add(np.vstack([[(0, 1.5, 17.1)], ring(0.96, 17.1)]), np.tile((0, 0, 1.0), (34, 1)), [(0, i, i + 1) for i in range(1, 33)], (0.62, 0.63, 0.65), shade=1.0)
    b.add(np.vstack([[(0, 1.5, 13.6)], ring(0.94, 13.6)]), np.tile((0, 0, -1.0), (34, 1)), [(0, i, i + 1) for i in range(1, 33)], (0.70, 0.71, 0.72), shade=0.8)
    for x in (-6, 0, 6):
        b.box((x, 0.5, 13.35), (3.6, 2.4, 0.2), (2.8, 2.7, 2.4), bottom=True, pattern=255)
    b.lathe((11.5, 1.5, 17.0), [(0.6, 0), (1.9, 1.2), (2.1, 2.2), (1.5, 3.7), (0.0, 6.2)], BLUE, 14, rough=0.2, coat=1.0)      # a drop as the sign
    b.box((0, 3.0, 0.3), (15, 4.4, 0.6), (0.62, 0.62, 0.6))
    for x, c in ((-4.6, RED), (4.6, BLUE)):
        b.box((x, 3.0, 0.9), (3.4, 2.4, 6.6), WHITE, rough=0.35, coat=0.5)
        b.box((x, 3.0, 5.4), (3.6, 2.6, 2.8), c, rough=0.35, coat=0.5, bottom=True)
        b.quad([(x - 1.3, 1.64, 6.0), (x + 1.3, 1.64, 6.0), (x + 1.3, 1.64, 7.7), (x - 1.3, 1.64, 7.7)], (0.04, 0.05, 0.05), rough=0.1)
        for k in range(3):
            segments(b, x - 0.75 + 0.75 * k, 1.58, 6.4, 0.95, (3 * k + int(x + 5)) % 10, (1.8, 1.7, 1.2))
        way = [np.array(q, float) for q in ((x + 1.8, 2.6, 4.8), (x + 2.6, 2.0, 3.0), (x + 2.4, 1.8, 1.3), (x + 1.9, 1.75, 2.8), (x + 1.75, 1.8, 4.2))]
        for p, q in zip(way, way[1:]):
            b.bar(p, q, 0.16, DARK, 5)
    car(b, -1.0, -4.8, 0.35, 0.12, SUN, 1.65)
    h = guy(b, 7.6, -2.0, 0.35, TEAL, NAVY, PI, "fwd", 5.0, TEAL)
    b.box(h[1] + (-0.3, 0.1, -1.7), (1.4, 0.8, 1.6), RED)
    for x, y, c in ((13.6, -3.6, BLUE), (13.0, -6.4, SUN)):
        b.lathe((x, y, 0.3), [(1.25, 0), (1.25, 1.2), (1.35, 1.3), (1.25, 1.4), (1.25, 2.6), (1.35, 2.7), (1.25, 2.8), (1.25, 4.0), (0, 4.0)], c, 10, rough=0.4, coat=0.4)
    b.box((-14.2, -5.0, 0.3), (2.6, 1.6, 4.0), RED, 0.2)


def giant_cup(b):
    for r, z, c in ((9.6, 0, (0.60, 0.59, 0.56)), (7.4, 1.3, (0.70, 0.69, 0.66))):
        b.lathe((0, 0, z), [(r, 0), (r, 1.1), (r - 0.2, 1.3), (0, 1.3)], c, 28, rough=0.6)
    a = np.linspace(0, 2 * PI, 29)
    ring = lambda r, z: np.stack([r * np.cos(a), r * np.sin(a), 0 * a + z], 1)
    skin(b, [ring(5.0, 2.6), ring(4.7, 4.1), ring(4.5, 5.6)][::-1], lambda i, j: np.where(((i + j) % 2 == 0)[..., None], np.array(WHITE), np.array(DARK)), rough=0.3, coat=0.5)
    b.cylinder((0, 0, 5.6), 4.8, 0.7, (0.09, 0.04, 0.02), 24, rough=0.3, coat=0.8)
    cup(b, 6.3, 16.0, 20)
    wreath(b, (0, 0, 2.75), 5.9, np.eye(3), 30, 1.5)
    posts(b, [(-10.6, -3.6), (-8.0, -8.0), (-3.0, -10.6), (3.0, -10.6), (8.0, -8.0), (10.6, -3.6)], BLUE)
    h = guy(b, -13.0, -8.8, 0, SUN, JEANS, 0.75, "fwd", 5.2)
    b.box((h[0] + h[1]) / 2 + (0, 0, 0.4), (0.5, 1.4, 0.9), DARK, 0.75, bottom=True)
    guy(b, 12.4, -8.0, 0, TEAL, KHAKI, 2.5, "up", 3.6, ORANGE)


def fans(b):
    lawn(b, 38, 17, 0.35, wild=0.10)
    b.box((0.5, 0.6, 0.2), (34, 6.0, 1.4), WOOD, rough=0.8, pattern=3)
    for x, y, p in ((-12.5, 0.5, JEANS), (-7.6, 1.6, KHAKI), (1.0, 1.4, NAVY), (9.4, 1.0, JEANS), (-3.4, -1.0, JEANS), (5.4, -1.2, WHITE), (13.6, 0.0, NAVY)):
        b.bar((x, y, 1.5), (x, y, 4.2), 0.6, p, 5)
    for k, (x, y, c, p, pose, h, hat) in enumerate(((-12.5, 0.5, RED, JEANS, "up", 5.2, None), (-7.6, 1.6, SUN, KHAKI, "one", 5.4, None), (-3.4, -1.0, BLUE, JEANS, "clap", 4.9, BLUE), (1.0, 1.4, ORANGE, NAVY, "up", 5.3, None), (5.4, -1.2, TEAL, WHITE, "one", 3.7, SUN), (9.4, 1.0, WHITE, JEANS, "up", 5.1, RED), (13.6, 0.0, SUN, NAVY, "one", 5.3, None))):
        q = guy(b, x, y, 1.6, c, p, FRONT + b.rng.uniform(-0.3, 0.3), pose, h, hat, legs=False)
        if pose == "one":
            s = (0.62, 0.30, 0.42)[(k // 2) % 3] if k != 4 else 0.24
            top = q[1] + (0.6 if x < 0 else -0.5, 0, 14 * s + 4)
            b.bar(q[1] - (0, 0, 0.9), top, 0.14, WOOD, 5)
            flag(b, top[0], top[1], 0, top[2], ((WHITE, DARK), (BLUE, SUN, BLUE), (ORANGE, DARK, ORANGE))[(k // 2) % 3], (0.1, PI + 0.1, 0.2)[(k // 2) % 3], s, int(k == 1), base=False)
        elif k in (0, 3):                                                # a scarf held high
            b.quad([q[0] - (0, 0, 0.5), q[1] - (0, 0, 0.5), q[1] + (0, 0, 0.5), q[0] + (0, 0, 0.5)], (WHITE, BLUE)[k // 3], rough=0.9)
    for x in (-12.4, 0, 12.4):                                           # a barrier in front of them, with a long banner
        b.bar((x - 6, -4.8, 4.0), (x + 6, -4.8, 4.0), 0.22, STEEL, 5, metal=0.8, rough=0.3)
        for e in (-6, 6):
            b.bar((x + e, -4.8, 0.2), (x + e, -4.8, 4.0), 0.22, STEEL, 5, metal=0.8, rough=0.3)
            b.box((x + e * 0.9, -4.8, 0.2), (0.5, 3.2, 0.25), STEEL)
    X = np.linspace(-18, 18, 15)
    wave = -5.1 + 0.18 * np.sin(X * 1.3)
    skin(b, [np.stack([X, wave, 0 * X + z], 1) for z in (0.7, 1.35, 3.1, 3.8)], lambda i, j: np.where((i == 1)[..., None], np.where((j % 2 == 0)[..., None], np.array(WHITE), np.array(RED)), np.array(NAVY)), rough=0.8, shade=0.95)
    b.lathe((16.0, -1.0, 1.6), [(1.3, 0), (1.35, 0.3), (1.35, 2.6), (1.3, 2.9), (0, 2.9)], RED, 12, rough=0.4)                      # a drum
    b.lathe((16.0, -1.0, 1.6), [(1.38, 0.1), (1.38, 0.5)], WHITE, 12)
    b.lathe((16.0, -1.0, 1.6), [(1.38, 2.4), (1.38, 2.8), (0, 2.95)], WHITE, 12)


def tyre_corner(b):
    a = np.linspace(-1.12, 1.12, 8)
    for k, q in enumerate(a):
        stack(b, 19 * math.sin(q), 7.5 - 12.5 * math.cos(q) + 2.0, 2.25, 3 if k % 3 else 2, (BLUE, WHITE, BLUE, SUN)[k % 4], 8)
    for k, x in enumerate((-9.4, 9.4)):
        stack(b, x, 6.4, 2.25, 4, (SUN, WHITE)[k % 2], 8)
    way = [(-20.5, 9.0), (-12, 10.6), (12, 10.6), (20.5, 9.0)]
    for p, q in zip(way, way[1:]):
        sheet(b, p, q, 5.0, 12.2, 5, rough=0.4)
        b.quad([(*q, 5.0), (*p, 5.0), (*p, 12.2), (*q, 12.2)], (0.4, 0.4, 0.42))
    for x, y in way + [(-4, 10.6), (4, 10.6)]:
        b.bar((x, y + 0.6, 0), (x, y + 0.6, 17.5), 0.32, STEEL, 5, metal=0.6)
        b.bar((x, y + 0.6, 17.5), (x, y - 1.8, 19.4), 0.28, STEEL, 5, metal=0.6)
    for z in (13.2, 14.6, 16.0, 17.4):
        for p, q in zip(way, way[1:]):
            b.bar((p[0], p[1] + 0.6, z), (q[0], q[1] + 0.6, z), 0.08, STEEL, 3)
    guy(b, 2.0, 4.6, 0.0, ORANGE, ORANGE, FRONT, "hip", 5.2, WHITE)
    b.box((0, 9.4, 0), (24, 1.2, 1.2), PAVE)


def tv_crane(b):
    patch(b, 22, 16, (0.10, 0.105, 0.115), 0.25, at=(-4, 0), corner=8, edge=(0.45, 0.46, 0.48))
    b.cylinder((-4, 1, 0.2), 3.4, 1.0, SUN, 16, rough=0.4)
    for q in range(4):
        a = q * PI / 2 + 0.6
        b.bar((-4, 1, 0.9), (-4 + 5.4 * math.cos(a), 1 + 5.4 * math.sin(a), 0.45), 0.32, DARK, 6)
    b.cylinder((-4, 1, 1.2), 0.9, 7.6, DARK, 12, r2=0.7, rough=0.4)
    d = np.array((25.0, -2.5, 11.5))
    low, high = np.array((-13.0, 1.9, 4.9)), np.array((-13.0, 1.9, 4.9)) + d
    P.truss(b, low, high, 1.5, WHITE, 11)
    b.bar((-4, 1, 9.0) + np.array((0, -1.2, 0)), (-4, 2.2, 9.0), 0.75, SUN, 10)
    top = np.array((-4, 1.0, 14.2))                                      # ropes that keep it straight
    b.bar((-4, 1, 9.4), top, 0.25, WHITE, 5)
    for e in (low, low + d * 0.72, high):
        b.bar(top, e, 0.08, DARK, 3)
    b.box(low - (0.6, 0, 1.8), (2.6, 2.8, 3.4), RED, -0.1, bottom=True, rough=0.4)
    b.box(low - (3.0, 0, 1.4), (1.8, 2.4, 2.6), DARK, -0.1, bottom=True)
    b.bar(high, high - (-0.4, 0, 2.4), 0.3, DARK, 6)                    # the camera hangs from its end
    m = high + (0.4, 0, -4.6)
    put(b, m, rot(z=0.55), lambda t: camera(t))
    h = guy(b, -9.4, -2.6, 0.25, NAVY, KHAKI, 0.5, "fwd", 5.2, DARK)
    b.bar((h[0] + h[1]) / 2, low + d * 0.13, 0.12, STEEL, 4)
    b.box((h[0] + h[1]) / 2 - (0, 0, 0.3), (0.5, 1.7, 1.2), DARK, 0.5, bottom=True)
    for q in (0.3, 2.4, 4.5):                                            # a second one stands on the ground
        b.bar((6.5, -3.6, 4.2), (6.5 + 1.7 * math.cos(q), -3.6 + 1.7 * math.sin(q), 0), 0.17, STEEL, 5)
    put(b, (6.5, -3.6, 4.2), rot(z=-1.2), camera)
    guy(b, 5.5, -0.6, 0, WHITE, JEANS, -1.2, "fwd", 5.2, DARK)
    b.box((12.4, -1.0, 0), (4.0, 3.0, 2.8), (0.30, 0.31, 0.33), 0.2, rough=0.4)
    b.box((12.4, -1.0, 2.8), (4.2, 3.2, 0.3), STEEL, 0.2, metal=0.8)


def camera(t):
    """A television camera that looks to +x; its foot is at z = 0"""
    t.box((0, 0, 0.0), (1.2, 1.0, 0.4), STEEL, bottom=True)
    t.box((0, 0, 0.4), (4.0, 1.6, 2.0), (0.10, 0.105, 0.115), bottom=True, rough=0.4)
    t.box((-0.4, 0, 2.4), (2.4, 0.5, 0.5), DARK, bottom=True)
    t.bar((2.0, 0, 1.4), (3.2, 0, 1.4), 0.7, DARK, 10)
    t.bar((3.2, 0, 1.4), (3.8, 0, 1.4), 0.95, DARK, 10)
    disc(t, np.array((3.82, 0, 1.4)), np.array((1.0, 0, 0)), 0.78, (0.05, 0.10, 0.20), 10, rough=0.05, coat=1.0)
    t.box((-0.6, -0.86, 1.6), (0.5, 0.12, 0.4), (2.6, 0.12, 0.06), bottom=True, pattern=255)


def tow_truck(b):
    c = SUN
    b.box((-5, 0, 1.6), (24, 6.6, 1.0), DARK, bottom=True)
    side = np.array([(-17.4, 2.2), (-17.9, 5.0), (-16.8, 6.4), (-13.4, 7.0), (-12.2, 10.8), (-6.6, 11.0), (-6.2, 7.4), (-6.2, 2.2)])
    skin(b, [[(x, y, z) for x, z in side] for y in (-3.6, 3.6)], c, rough=0.28, coat=0.8)
    for y in (-3.6, 3.6):
        b.add([(x, y, z) for x, z in side], np.tile((0, np.sign(y), 0.0), (8, 1)), [(0, 1, 2), (0, 2, 3), (0, 3, 7), (3, 6, 7), (3, 4, 5), (3, 5, 6)], c, rough=0.28, coat=0.8)
        b.quad([(-12.7, y * 1.02, 7.2), (-7.4, y * 1.02, 7.2), (-7.4, y * 1.02, 10.2), (-11.6, y * 1.02, 10.2)], GLASS, rough=0.08, coat=1.0)
        b.ball((-17.6, y * 0.72, 4.6), 0.65, (0.9, 0.88, 0.8), 7, rough=0.1, coat=1.0)
    b.quad([(-13.5, -3.1, 7.2), (-13.5, 3.1, 7.2), (-12.35, 3.0, 10.4), (-12.35, -3.0, 10.4)], GLASS, rough=0.08, coat=1.0)
    b.box((-18.0, 0, 1.6), (0.8, 7.4, 1.5), STEEL, bottom=True, metal=0.9, rough=0.25)
    b.box((-9.3, 0, 11.0), (1.6, 5.2, 0.4), DARK)
    for y in (-1.6, 1.6):
        b.cylinder((-9.3, y, 11.4), 0.6, 1.1, (0.95, 0.42, 0.02), 8, rough=0.15, coat=1.0)
    b.box((0.6, 0, 2.6), (13.0, 7.2, 2.0), c, rough=0.28, coat=0.8, bottom=True)
    for k in range(6):                                                   # slanted stripes on its side
        x = -5.2 + 2.0 * k
        b.quad([(x, -3.66, 2.7), (x + 1.0, -3.66, 2.7), (x + 2.0, -3.66, 4.5), (x + 1.0, -3.66, 4.5)], DARK, rough=0.4)
    for y in (-1.5, 1.5):                                                # the crane
        b.bar((-3.6, y, 4.6), (7.8, y * 0.5, 14.6), 0.42, WHITE, 6, rough=0.4)
        b.bar((3.6, y, 4.6), (5.0, y * 0.6, 12.0), 0.36, WHITE, 6, rough=0.4)
    b.bar((7.8, -1.2, 14.6), (7.8, 1.2, 14.6), 0.8, RED, 10)
    b.bar((-3.4, -2.0, 5.6), (-3.4, 2.0, 5.6), 1.1, STEEL, 9, metal=0.8)
    b.bar((-3.4, 0, 6.6), (7.6, 0, 15.3), 0.09, DARK, 3)
    b.bar((8.5, 0, 14.6), (9.4, 0, 7.0), 0.10, DARK, 4)
    for x in (-13.6, 3.4):
        for y in (-3.4, 3.4):
            wheel(b, (x, y, 2.0), (0, np.sign(y), 0), 2.0, 1.4, STEEL, 13)
    put(b, (14.6, 0, 2.4), rot(y=0.24, z=PI), lambda t: P.racer(t, (0, 0, 0), 0, BLUE, WHITE, 1.45))
    b.bar((9.4, -1.6, 5.4), (9.4, 0, 7.0), 0.10, DARK, 4)
    b.bar((9.4, 1.6, 5.4), (9.4, 0, 7.0), 0.10, DARK, 4)
    b.bar((9.4, -1.8, 5.0), (9.4, 1.8, 5.0), 0.3, ORANGE, 6)
    guy(b, 9.0, -6.2, 0, ORANGE, NAVY, PI / 2 + 0.4, "one", 5.2, WHITE)


def cafe(b):
    patch(b, 38, 24, (0.42, 0.25, 0.115), 0.6, corner=10, edge=(0.22, 0.125, 0.055), pattern=3)
    for y in np.arange(-9.6, 10, 2.4):
        b.quad([(-17.6, y, 0.63), (17.6, y, 0.63), (17.6, y + 0.12, 0.63), (-17.6, y + 0.12, 0.63)], (0.16, 0.09, 0.04), shade=0.9)
    for x, y, h, c, d in ((-11.0, -1.5, 13.0, RED, WHITE), (1.0, 4.4, 16.0, BLUE, WHITE), (11.6, -2.2, 12.0, SUN, WHITE)):
        parasol(b, x, y, 0.6, h, 6.6 if h > 14 else 5.6, c, d, 10)
        b.cylinder((x, y, 0.6), 1.2, 0.3, DARK, 8)
        b.lathe((x, y, 3.9), [(2.3, 0), (2.3, 0.3), (0, 0.32)], WHITE, 9, rough=0.35)
        for q in (0.7, 2.6):
            b.cylinder((x + 1.2 * math.cos(q), y + 1.2 * math.sin(q), 4.2), 0.28, 0.9, (ORANGE, SUN)[int(q)// 2], 6, rough=0.15, coat=1.0)
    for x, y, t, c, hat in ((-14.2, -2.0, 0.15, TEAL, None), (-7.6, -1.0, PI, SUN, RED), (8.4, -2.0, 0.0, RED, None), (14.8, -2.6, PI, BLUE, WHITE)):
        b.cylinder((x, y, 0.6), 0.75, 1.75, WOOD, 7, r2=0.95)
        guy(b, x, y, 2.35, c, JEANS, t, "sit", 5.0, hat)
    h = guy(b, 2.0, -3.4, 0.6, WHITE, DARK, FRONT + 0.5, "one", 5.2)
    b.cylinder(h[1], 1.3, 0.12, STEEL, 10, metal=1.0)
    for k, q in enumerate((-0.5, 0.5)):
        b.cylinder(h[1] + (q, 0.1, 0.1), 0.27, 1.1, (RED, ORANGE)[k], 6, rough=0.15, coat=1.0)
    b.cone((16, 8.4, 2.6), 1.5, 8.0, (0.05, 0.16, 0.04), 9, pattern=21, rough=0.9)
    for x in (-16.0, 16.0):
        b.box((x, 8.4, 0.6), (5.0, 2.6, 2.2), WHITE, rough=0.6)
        if x < 0:
            flowers(b, x, 8.4, 2.4, (RED, SUN, WHITE), 2.6, 6)


def kart(b, x, y, turn, color, second, driver=True, z=0.0, size=1.0):
    """A small racing kart, 7 cm long, with its driver"""
    def draw(t):
        t.box((0, 0, 0.5), (6.2, 2.6, 0.3), DARK, bottom=True)
        t.box((3.0, 0, 0.45), (1.2, 3.6, 0.9), color, taper=0.8, bottom=True, rough=0.3, coat=0.7)
        t.box((1.9, 0, 0.9), (1.8, 1.4, 1.1), color, taper=0.6, rough=0.3, coat=0.7)
        for s in (-1, 1):
            t.box((0.0, s * 1.75, 0.45), (2.8, 0.8, 0.9), second, taper=0.85, bottom=True, rough=0.3, coat=0.7)
            for u, r in ((2.0, 0.72), (-2.3, 0.88)):
                t.bar((u, s * 1.35, r), (u, s * 2.35, r), r, RUBBER, 9, rough=0.8)
                disc(t, np.array((u, s * 2.37, r)), np.array((0, s, 0.0)), r * 0.6, WHITE, 8)
        t.box((-1.0, 0, 0.8), (1.5, 1.6, 0.5), DARK)
        t.box((-1.8, 0, 0.9), (0.35, 1.6, 1.7), DARK)
        t.box((-3.2, 0, 0.5), (0.6, 3.8, 0.9), color, bottom=True, rough=0.3, coat=0.7)
        if driver:
            h = guy(t, -0.9, 0, 1.15, color, second, 0.0, "sit", 4.4, second, "helmet")
            t.bar((h[0] + h[1]) / 2 + (0.05, 0, 0), (1.7, 0, 1.6), 0.12, DARK, 4)
            t.bar(h[0], h[1], 0.16, DARK, 5)
    put(b, (x, y, z), rot(z=turn), draw, size)


def kart_grid(b):
    patch(b, 34, 25, TAR, 0.2, corner=12, edge=(0.62, 0.61, 0.58), pattern=3)
    squares(b, 0, -9.6, 0.235, 32, 0.01, 22, 2, 2.9)
    for x, y in ((-6.6, -2.6), (6.6, 0.8)):                            # the places they start from
        for p, q in (((-3.6, -4.6), (3.6, -4.6)), ((-3.6, -4.6), (-3.6, -1.6)), ((3.6, -4.6), (3.6, -1.6))):
            b.ribbon([(x + p[0], y + p[1]), (x + q[0], y + q[1])], 0.45, WHITE, 0.235)
    kart(b, -6.6, -2.6, FRONT, RED, WHITE, z=0.2, size=1.05)
    kart(b, 6.6, 0.8, FRONT, BLUE, SUN, z=0.2, size=1.05)
    for x in (-15.2, 15.2):
        b.box((x, 6.5, 0.2), (2.6, 3.0, 1.2), SUN, rough=0.5)
        b.bar((x, 6.5, 1.0), (x, 6.5, 21.0), 0.55, WHITE, 7, rough=0.4)
    b.box((0, 6.5, 19.2), (32, 1.6, 1.4), WHITE, bottom=True, rough=0.4)
    squares(b, 0, 5.62, 19.2, 32, 1.4, 22, 1)
    b.box((0, 5.6, 13.8), (19, 1.2, 4.6), DARK, bottom=True, rough=0.4)
    for x in (-7, 7):
        b.bar((x, 6.0, 18.3), (x, 6.3, 19.4), 0.3, STEEL, 5)
    for k in range(5):
        x, on = -7.2 + 3.6 * k, k < 3
        disc(b, np.array((x, 4.95, 16.1)), np.array((0, -1.0, 0)), 1.5, (3.0, 0.16, 0.05) if on else (0.10, 0.012, 0.010), 14, pattern=255 if on else 0)
        b.quad([(x - 1.5, 4.95, 17.5), (x + 1.5, 4.95, 17.5), (x + 1.3, 3.9, 17.7), (x - 1.3, 3.9, 17.7)], DARK)
    for x, c in ((-13.6, ORANGE), (13.6, TEAL)):
        flag(b, x * 1.12, 6.5, 20.4, 3.4, (c, WHITE, c), 0.2 if x < 0 else PI - 0.2, 0.22)
    h = guy(b, 13.4, -6.0, 0.2, WHITE, DARK, PI / 2, "one", 5.2, SUN)
    b.bar(h[1] - (0, 0, 0.7), h[1] + (0, 0, 3.4), 0.12, WOOD, 5)
    flag(b, h[1][0], h[1][1], 0, h[1][2] + 3.5, (WHITE, DARK), PI - 0.25, 0.26, 1, base=False)


def souvenirs(b):
    patch(b, 28, 19, PAVE, 0.25, corner=6, edge=(0.6, 0.59, 0.56), pattern=3)
    b.box((0, 0.5, 0.2), (17, 8.0, 4.4), BLUE, rough=0.5)
    for k in range(8):
        x = -7.4 + 2.12 * k
        if k % 2 == 0:
            b.box((x, -3.6, 0.3), (2.0, 0.2, 4.1), WHITE, rough=0.5)
    b.box((0, 0.2, 4.6), (18, 9.2, 0.5), WOOD, bottom=True, rough=0.6)
    b.box((0, 4.2, 5.0), (17, 0.6, 9.0), CREAM, rough=0.7)
    for x in (-8.4, 8.4):
        for y in (-3.8, 4.2):
            b.bar((x, y, 4.8), (x, y, 14.0), 0.28, WHITE, 5)
    t = np.linspace(0, PI, 8)                                            # a round roof in stripes
    X = np.linspace(-9.8, 9.8, 11)
    skin(b, [np.stack([X, 0 * X + 0.4 - 5.4 * math.cos(q), 0 * X + 13.6 + 3.6 * math.sin(q)], 1) for q in t], lambda i, j: np.where((j % 2 == 0)[..., None], np.array(SUN), np.array(WHITE)), rough=0.7, shade=0.97)
    skin(b, [np.stack([X, 0 * X - 5.0, 0 * X + z], 1) for z in (12.4, 13.6)], lambda i, j: np.where((j % 2 == 0)[..., None], np.array(SUN), np.array(WHITE)), rough=0.7, shade=0.95)
    for e in (-9.8, 9.8):
        b.add([(e, 0.4 - 5.4 * math.cos(q), 13.6 + 3.6 * math.sin(q)) for q in t], np.tile((np.sign(e), 0, 0.0), (8, 1)), [(0, i, i + 1) for i in range(1, 7)], SUN, shade=0.9)
    for k, c in enumerate((RED, TEAL, WHITE, ORANGE)):                   # shirts on a line
        x = -5.8 + 3.9 * k
        P7 = [(-1.0, 0), (1.0, 0), (1.0, 2.2), (1.7, 1.8), (2.0, 2.7), (0.8, 3.5), (-0.8, 3.5), (-2.0, 2.7), (-1.7, 1.8), (-1.0, 2.2)]
        b.add([(x + u, 3.7, 8.6 + v) for u, v in P7], np.tile((0, -1.0, 0.1), (10, 1)), [(0, 1, 2), (0, 2, 9), (2, 3, 4), (2, 4, 5), (2, 5, 6), (2, 6, 9), (9, 6, 7), (9, 7, 8)], c, rough=0.9, shade=0.9)
    for k in range(5):                                                   # caps on the counter
        x, c = -6.6 + 2.5 * k, (RED, SUN, BLUE, ORANGE, TEAL)[k]
        b.lathe((x, -2.6, 5.1), [(0.95, 0), (0.85, 0.5), (0.0, 0.95)], c, 9, rough=0.7)
        b.box((x, -3.6, 5.1), (1.2, 1.0, 0.12), c, bottom=True)
    guy(b, 3.6, 0.6, 2.8, RED, NAVY, FRONT, "fwd", 5.4, RED, legs=False)
    guy(b, -3.6, -7.4, 0.25, WHITE, JEANS, PI / 2 - 0.2, "fwd", 5.1)
    knot = np.array((11.6, -4.0, 5.0))                                   # balloons
    b.box((11.6, -4.0, 0.2), (1.4, 1.4, 1.2), DARK)
    b.bar((11.6, -4.0, 1.0), knot, 0.12, STEEL, 4)
    for k in range(7):
        a = k * 2.4
        p = knot + (2.2 * math.cos(a), 1.8 * math.sin(a), 10.5 + 3.4 * (k / 6) + 1.2 * math.sin(k * 1.7))
        b.bar(knot, p, 0.05, WHITE, 3)
        b.ball(p, 1.75, (RED, SUN, BLUE, WHITE, ORANGE, TEAL, SUN)[k], 9, squash=1.18, rough=0.15, coat=1.0)


def ice_cart(b):
    b.box((0, 0, 1.7), (9.0, 5.0, 4.6), WHITE, rough=0.35, coat=0.6, bottom=True)
    b.quad([(-4.5, -2.55, 3.0), (4.5, -2.55, 3.0), (4.5, -2.55, 4.2), (-4.5, -2.55, 4.2)], ORANGE, rough=0.4)
    b.box((0, 0, 6.3), (9.6, 5.6, 0.5), (0.62, 0.64, 0.66), bottom=True, metal=0.8, rough=0.25)
    for x in (-3, 0, 3):
        b.cylinder((x, 0, 6.8), 1.0, 0.3, STEEL, 9, metal=1.0, rough=0.3)
    for x in (-2.6, 2.6):
        for y in (-2.7, 2.7):
            wheel(b, (x, y, 1.8), (0, np.sign(y), 0), 1.8, 0.35, SUN, 12)
    b.bar((4.6, 0, 5.4), (7.0, 0, 6.2), 0.2, STEEL, 5)
    b.bar((7.0, -1.8, 6.2), (7.0, 1.8, 6.2), 0.24, WOOD, 5)
    parasol(b, -1.6, 1.4, 6.6, 10.5, 6.4, ORANGE, WHITE, 14)
    put(b, (3.2, -0.8, 6.8), rot(y=0.05), lambda t: (t.lathe((0, 0, 0), [(0.25, 0), (1.15, 3.2), (1.25, 3.4)], (0.60, 0.34, 0.12), 10, pattern=3), t.ball((0, 0, 4.0), 1.35, (0.80, 0.66, 0.42), 9, rough=0.6), t.ball((0.1, 0, 5.9), 1.1, (0.30, 0.13, 0.055), 8, rough=0.6), t.ball((0.1, 0, 7.2), 0.4, RED, 5, rough=0.2)))
    guy(b, 8.6, 0.6, 0, WHITE, NAVY, PI + 0.3, "fwd", 5.4, ORANGE)
    h = guy(b, -6.8, -4.4, 0, SUN, JEANS, 0.7, "one", 3.7, BLUE)
    b.cone(h[1] + (0, 0, 0.0), 0.3, 0.5, (0.60, 0.34, 0.12), 6)
    b.ball(h[1] + (0, 0, 0.6), 0.42, WHITE, 6)
    guy(b, -9.2, -2.8, 0, TEAL, KHAKI, 0.4, "hip", 5.0)


def band(b):
    """A small stage with a round shell and three musicians"""
    patch(b, 41, 25, PAVE, 0.25, corner=6, edge=(0.60, 0.58, 0.54), pattern=3)
    t = np.linspace(PI, 0, 17)                                           # the deck: a half circle, straight in front
    out = lambda r, z: np.stack([r * np.cos(t), 1.0 + 0.72 * r * np.sin(t), 0 * t + z], 1)
    b.quad([(-14.5, 1, 2.6), (14.5, 1, 2.6), (14.5, -5.5, 2.6), (-14.5, -5.5, 2.6)][::-1], np.array(WOOD) * 1.5, rough=0.6, shade=1.0, pattern=3)
    b.quad([(-14.5, -5.5, 0.2), (14.5, -5.5, 0.2), (14.5, -5.5, 2.6), (-14.5, -5.5, 2.6)], TEAL, rough=0.6)
    for k in range(9):
        b.quad([(-12.8 + 3.2 * k + x, -5.62, z) for x, z in ((-0.75, 0.7), (0.75, 0.7), (0.75, 2.1), (-0.75, 2.1))], SUN, rough=0.5)
    for e in (-14.5, 14.5):
        b.quad([(e, -5.5, 0.2), (e, 1, 0.2), (e, 1, 2.6), (e, -5.5, 2.6)], TEAL, rough=0.6)
    b.add(np.vstack([[(0, 1.0, 2.6)], out(14.5, 2.6)]), np.tile((0, 0, 1.0), (18, 1)), [(0, i, i + 1) for i in range(1, 17)], np.array(WOOD) * 1.4, shade=1.0)
    q = np.linspace(0, PI / 2, 7)                                        # the shell: a quarter of a ball in stripes
    shell = lambda k, back: np.array([[(14.5 * k * math.cos(h) * math.cos(v), 1.0 + 10.6 * k * math.sin(v) * math.cos(h), 2.6 + 18.6 * k * math.sin(h)) for v in t] for h in q])
    skin(b, shell(1.0, 0), lambda i, j: np.where((j // 2 % 2 == 0)[..., None], np.array(ORANGE), np.array(CREAM)), rough=0.6, shade=0.92)
    skin(b, shell(1.085, 1)[::-1][::2, ::2], TEAL, rough=0.6)
    a = np.linspace(0, PI, 19)                                           # its thick front edge, with lamps
    arc = lambda r, y: np.stack([14.5 * r * np.cos(a), 0 * a + y, 2.6 + 18.6 * r * np.sin(a)], 1)
    skin(b, [arc(0.98, 0.6), arc(1.09, 0.6)], WHITE, rough=0.4)
    skin(b, [arc(1.09, 0.6), arc(1.09, 1.6)], WHITE, rough=0.4)
    for i in range(1, 18, 2):
        disc(b, arc(1.035, 0.5)[i], np.array((0, -1.0, 0)), 0.45, (2.4, 1.9, 1.0), 6, pattern=255)
    for e in (-1, 1):                                                    # boxes for the sound
        for k in range(2):
            b.box((e * 17.0, -2.6, 0.25 + 4.6 * k), (3.8, 3.4, 4.4), DARK, -e * 0.25, rough=0.6)
            n = np.array((-e * math.sin(0.25), -math.cos(0.25), 0))
            disc(b, np.array((e * 17.0, -2.6, 2.5 + 4.6 * k)) + n * 1.76, n, 1.35, STEEL, 10)
            disc(b, np.array((e * 17.0, -2.6, 2.5 + 4.6 * k)) + n * 1.80, n, 0.95, (0.09, 0.09, 0.10), 10)
    b.bar((0, 1.4, 4.4), (0, 3.4, 4.4), 1.7, RED, 12, rough=0.3, coat=0.6)                         # the drums
    disc(b, np.array((0, 1.38, 4.4)), np.array((0, -1.0, 0)), 1.62, WHITE, 12)
    for x, z in ((-2.5, 4.2), (2.5, 4.2), (-1.0, 6.0), (1.0, 6.0)):
        b.cylinder((x, 2.2, z), 0.85, 0.9, BLUE, 7, rough=0.3, coat=0.6)
    for x in (-3.5, 3.5):
        b.bar((x, 2.0, 2.6), (x, 2.0, 7.4), 0.10, STEEL, 3)
        b.lathe((x, 2.0, 7.3), [(1.3, 0), (0, 0.25)], GOLD, 9, metal=1.0, rough=0.25)
    guy(b, 0, 4.6, 4.4, SUN, NAVY, FRONT, "fwd", 5.2, legs=False)
    h = guy(b, -0.6, -3.0, 2.6, WHITE, DARK, FRONT, "one", 5.4)
    b.bar((-0.4, -4.3, 2.6), (-0.4, -4.1, 6.9), 0.10, DARK, 4)
    b.ball((-0.4, -4.0, 7.0), 0.32, DARK, 5)
    for x, c, s in ((-8.0, RED, 1), (7.6, BLUE, -1)):                    # two guitars
        guy(b, x, -2.2, 2.6, c, NAVY, FRONT + 0.15 * s, "hip", 5.4)
        put(b, (x, -3.1, 5.0), rot(y=-0.35 * s), lambda t: (t.box((0, 0, -0.8), (1.7, 0.4, 1.6), SUN, rough=0.3, coat=0.7, bottom=True), t.box((s * 2.2, 0, -0.12), (3.0, 0.25, 0.3), WOOD, bottom=True)))
    for x, c, p in ((-10.4, SUN, "up"), (9.6, TEAL, "clap")):
        guy(b, x, -9.4, 0.25, c, JEANS, -FRONT, p, 4.7)


def playground(b):
    """A tower with a slide, a swing, a box of sand and a horse on a spring"""
    lawn(b, 44, 25, 0.4, wild=0.07)
    patch(b, 37, 18, (0.62, 0.47, 0.27), 0.5, (0, -0.5), 0.08, pattern=3)
    for x in (-15.4, -9.8):                                              # the tower
        for y in (0.2, 5.8):
            b.bar((x, y, 0.4), (x, y, 14.4), 0.42, WOOD, 6, rough=0.8)
    b.box((-12.6, 3, 7.2), (6.6, 6.6, 0.6), WOOD, bottom=True, rough=0.8)
    b.lathe((-12.6, 3, 14.0), [(5.7, 0), (0, 6.4)], RED, 4, smooth=False, turn=PI / 4, rough=0.6)
    b.ball((-12.6, 3, 20.5), 0.6, SUN, 6)
    railing(b, [(-15.4, 0.2), (-9.8, 0.2)], 7.8, 2.6, BLUE, 1.4)
    b.quad([(-15.6, 6.0, 7.8), (-9.6, 6.0, 7.8), (-9.6, 6.0, 10.6), (-15.6, 6.0, 10.6)], BLUE)
    guy(b, -13.4, 2.0, 7.8, SUN, JEANS, FRONT, "one", 3.9)
    u = np.linspace(0, 1, 9)                                             # the slide
    way = np.stack([-9.4 + 12.0 * u, 0 * u + 3.0, 7.9 - 7.0 * np.sin(u * PI / 2) ** 1.25 + 0.2 * u], 1)
    skin(b, [way + (0, y, z) for y, z in ((-1.7, 1.1), (-1.5, 0), (1.5, 0), (1.7, 1.1))], lambda i, j: np.array([SUN, np.array(SUN) * 1.05, SUN])[i], rough=0.25, coat=0.6)
    skin(b, [way + (0, y, z) for y, z in ((-1.85, 1.15), (-1.75, -0.35))][::-1], RED, rough=0.35)
    b.bar((-3.2, 3, 0.4), (-3.2, 3, 2.4), 0.35, BLUE, 6)
    guy(b, -4.8, 3.0, 2.75, TEAL, JEANS, 0.0, "up", 3.6, legs=False)
    for y in (-1.0, 1.0):                                                # a ladder at the left side
        b.bar((-18.6, 3 + y, 0.4), (-15.6, 3 + y, 7.8), 0.22, BLUE, 5)
    for k in range(5):
        b.bar((-18.1 + 0.6 * k, 2.0, 1.7 + 1.45 * k), (-18.1 + 0.6 * k, 4.0, 1.7 + 1.45 * k), 0.17, SUN, 4)
    for x in (6.0, 18.0):                                                # the swing
        for y in (-0.6, 6.6):
            b.bar((x, y, 0.4), (x, 3.0, 13.2), 0.42, BLUE, 6, rough=0.4)
    b.bar((5.2, 3, 13.2), (18.8, 3, 13.2), 0.42, RED, 7, rough=0.4)
    for x, lean, c in ((9.4, -0.42, ORANGE), (14.6, 0.30, WHITE)):
        m = np.array((x, 3 + 9.2 * math.sin(lean), 13.2 - 9.2 * math.cos(lean)))
        for e in (-1.05, 1.05):
            b.bar((x + e, 3, 13.2), m + (e, 0, 0), 0.10, DARK, 3)
        b.box(m, (2.7, 1.3, 0.25), DARK, bottom=True)
        guy(b, m[0], m[1], m[2] + 0.2, c, JEANS, FRONT, "sit", 3.8)
    skin(b, [[(4.0 + 3.6 * math.cos(v) * r, -5.8 + 2.7 * math.sin(v) * r, z) for v in np.linspace(0, 2 * PI, 9)] for r, z in ((1.0, 0.3), (1.0, 1.5), (0.84, 1.5), (0.84, 0.9))][::-1], WOOD, rough=0.8)     # the box of sand
    disc(b, np.array((4.0, -5.8, 1.0)), np.array((0, 0, 1.0)), 2.3, (0.72, 0.56, 0.33), 10)
    b.cone((4.8, -5.4, 1.0), 1.2, 1.6, (0.72, 0.56, 0.33), 9, rough=0.9)
    b.cylinder((2.7, -6.2, 1.0), 0.5, 0.9, RED, 7, r2=0.65)
    guy(b, 8.8, -5.8, 0.5, RED, KHAKI, PI, "fwd", 3.4)
    b.bar((-6.0, -6.2, 0.4), (-6.0, -6.2, 2.0), 0.55, STEEL, 7, metal=0.8)                          # the horse
    b.ball((-6.0, -6.2, 3.0), 1.25, WHITE, 8, squash=0.8, rough=0.4)
    b.bar((-5.2, -6.2, 3.3), (-4.3, -6.2, 5.0), 0.55, WHITE, 6, rough=0.4)
    b.bar((-4.5, -6.2, 5.0), (-3.4, -6.2, 4.6), 0.48, WHITE, 6, rough=0.4)
    b.box((-6.1, -6.2, 3.7), (1.3, 2.0, 0.4), RED, bottom=True)
    guy(b, 15.4, -7.2, 0.4, BLUE, NAVY, -FRONT + 0.5, "hip", 5.2, WHITE)
    for x, y, r in ((-18.6, -5.4, 1.5), (18.6, 9.0, 2.0)):
        bush(b, x, y, r, LEAF[1], 0.4)


def shady_tree(b):
    lawn(b, 30, 22, 0.5, wild=0.16)
    a = np.linspace(0, 2 * PI, 15)
    ring = lambda r, z: np.stack([1.5 + r * np.cos(a), 3.0 + r * np.sin(a), 0 * a + z], 1)
    skin(b, [ring(4.8, 0.3), ring(4.8, 1.7), ring(4.1, 1.75), ring(4.1, 1.2)][::-1], STONE, rough=0.9, pattern=3)
    b.add(np.vstack([[(1.5, 3.0, 1.3)], ring(4.2, 1.2)]), np.tile((0, 0, 1.0), (16, 1)), [(0, i, i + 1) for i in range(1, 15)], (0.10, 0.06, 0.03))
    b.cylinder((1.5, 3.0, 0.5), 1.15, 11.5, (0.17, 0.10, 0.055), 9, r2=0.7, pattern=3)
    for d in ((-3.6, -0.4, 13.2), (3.8, 0.4, 13.6), (0.2, -1.6, 15.4), (-1.2, 1.0, 18.2), (2.0, 0.6, 18.8)):
        b.bar((1.5, 3.0, 9.6), (1.5 + d[0] * 0.8, 3 + d[1], d[2] - 1), 0.35, (0.17, 0.10, 0.055), 5)
        b.ball((1.5 + d[0], 3.0 + d[1], d[2]), b.rng.uniform(3.9, 4.7), np.array(LEAF[1]) * b.rng.uniform(0.85, 1.25), 12, bumps=0.2, pattern=21, rough=0.9)
    bench(b, -5.2, -4.6, 0.12, 8.6)
    guy(b, -7.0, -4.9, 2.0, BLUE, JEANS, FRONT + 0.3, "sit", 5.0)
    guy(b, -3.6, -4.4, 2.0, ORANGE, KHAKI, FRONT - 0.2, "sit", 4.9, SUN)
    for x, y, r in ((6.5, -5.2, 2.0), (9.8, -2.4, 1.6), (10.4, 3.6, 2.2)):
        flowers(b, x, y, r, (WHITE, SUN, RED), 0.45, 7)
    for q in range(5):
        leaf(b, (1.5 + 3 * math.cos(q), 3 + 3 * math.sin(q), 1.3), (math.cos(q), math.sin(q), 1.2), (0, 0, 1.0), 2.0, 1.0, LEAF[1])
    b.ball((3.8, -7.0, 1.1), 0.75, WHITE, 8, rough=0.5)                  # a ball somebody forgot
    b.cylinder((-11.4, -3.0, 0.4), 0.9, 2.6, TEAL, 9, r2=1.05, rough=0.4)


# ---- row 2: buildings, parks and stands
def glass(b, x0, x1, y, z0, z1, n, frame=WHITE, floor=True):
    """A front of glass between posts; the sky shines in its upper part"""
    b.quad([(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], [(0.030, 0.055, 0.075)] * 2 + [(0.13, 0.24, 0.34)] * 2, rough=0.07, coat=1.0, shade=0.95)
    for x in np.linspace(x0, x1, n + 1):
        b.quad([(x - 0.22, y - 0.12, z0), (x + 0.22, y - 0.12, z0), (x + 0.22, y - 0.12, z1), (x - 0.22, y - 0.12, z1)], frame, rough=0.5)
    if floor:
        b.box(((x0 + x1) / 2, y, z0 - 0.4), (x1 - x0 + 0.5, 0.7, 0.6), frame, bottom=True, rough=0.5)


def railing(b, way, z, h=2.4, color=WHITE, step=4.0):
    for p, q in zip(way, way[1:]):
        for u in (h * 0.5, h):
            b.bar((*p, z + u), (*q, z + u), 0.14, color, 4)
        n = max(int(math.hypot(q[0] - p[0], q[1] - p[1]) / step), 1)
        for i in range(n + 1):
            x, y = p[0] + (q[0] - p[0]) * i / n, p[1] + (q[1] - p[1]) * i / n
            b.bar((x, y, z), (x, y, z + h), 0.13, color, 3)


def lamp(b, x, y, h=15.0, z=0.0, color=DARK):
    b.lathe((x, y, z), [(0.9, 0), (0.7, 0.6), (0.24, 1.2), (0.2, h - 2)], color, 7, rough=0.4)
    b.lathe((x, y, z + h - 2), [(0.45, 0), (0.85, 1.7)], (0.85, 0.78, 0.60), 6, smooth=False, rough=0.1, coat=1.0)
    b.cone((x, y, z + h - 0.3), 1.15, 0.9, color, 6)


def garages(b):
    patch(b, 92, 37, (0.36, 0.36, 0.37), 0.25, corner=14, edge=(0.60, 0.60, 0.58))
    y0, w = -5.0, 28.0
    for i, (one, two, n) in enumerate(((TEAL, WHITE, 3), (ORANGE, BLUE, 7), (RED, WHITE, 5))):
        x = (i - 1) * w
        a, c = x - w / 2 + 1.6, x + w / 2 - 1.6
        b.quad([(a, 16, 0.3), (c, 16, 0.3), (c, 16, 15), (a, 16, 15)], (0.42, 0.43, 0.45), shade=0.75)
        b.quad([(a, 15.9, 4.5), (c, 15.9, 4.5), (c, 15.9, 9.5), (a, 15.9, 9.5)], one, shade=0.85)
        b.quad([(a, 15.8, 9.6), (c, 15.8, 9.6), (c, 15.8, 10.4), (a, 15.8, 10.4)], two, shade=0.85)
        for q in (a, c):
            b.quad([(q, y0, 0.3), (q, 16, 0.3), (q, 16, 15), (q, y0, 15)], np.array(one) * 0.7 + 0.08, shade=0.8)
        b.quad([(a, y0, 15), (c, y0, 15), (c, 16, 15), (a, 16, 15)], (0.4, 0.4, 0.41), shade=0.7)
        b.quad([(a, y0 - 9, 0.29), (c, y0 - 9, 0.29), (c, 16, 0.29), (a, 16, 0.29)], (0.50, 0.51, 0.52), rough=0.25)
        for q in (a + 0.6, c - 0.6):
            b.quad([(q - 0.3, y0 - 9, 0.32), (q + 0.3, y0 - 9, 0.32), (q + 0.3, y0, 0.32), (q - 0.3, y0, 0.32)], SUN)
        for v in (-1, 7):
            b.box((x, v, 14.4), (w - 9, 1.2, 0.4), (3.2, 3.0, 2.7), 0, pattern=255, bottom=True)
        b.box((x, y0 - 0.3, 12.4), (w - 3.0, 0.9, 3.4), one, bottom=True, rough=0.4, coat=0.4)
        squares(b, x + 6.2, y0 - 0.80, 12.8, 9, 2.4, 6, 2)
        segments(b, x - 8.4, y0 - 0.82, 12.9, 2.2, n, WHITE)
        for v in b.v[-7:]:
            if v["stuff"][0, 2] == 255 and len(v) == 4:
                v["stuff"][:, 2] = 0
                v["light"][:, :3] = SKY
        if i != 1:
            P.racer(b, (x + 0.5, y0 - 1.5, 0.3), FRONT + 0.10 * (i - 1), one, two, 1.85)
        else:
            stack(b, x - 6, y0 + 1, 2.5, 4, RUBBER, 10)
            b.box((x + 6.5, y0 + 4, 0.3), (7, 3.4, 6.0), BLUE, rough=0.35, coat=0.6)
            b.box((x + 6.5, y0 + 4, 6.3), (7.4, 3.8, 0.4), DARK)
        guy(b, x - 8.2, y0 - 4.5 - i, 0.3, one, NAVY, 0.3, "fwd", 5.4)
        if i == 1:
            guy(b, x + 8.6, y0 - 2.6 + i, 0.3, one, NAVY, 2.6, "hip", 5.4, two)
    for i in range(4):
        x = (i - 1.5) * w
        b.box((x, y0 + 1, 0.3), (3.2, 3.4, 16), WHITE, rough=0.5)
        b.box((x, y0 - 0.85, 2.5), (1.6, 0.3, 8), BLUE, rough=0.5, bottom=True)
    b.box((0, 17, 0), (87, 1.6, 34), (0.55, 0.56, 0.58))
    for e in (-43, 43):
        b.box((e, 6, 0), (1.4, 22, 34), WHITE, rough=0.6)
    b.box((0, 4.5, 16), (90, 27, 1.8), WHITE, bottom=True, rough=0.5)
    sheet(b, (-45, -9.1), (45, -9.1), 16.0, 17.8, 6)
    railing(b, [(-44, -8.3), (44, -8.3)], 17.8, 3.0, STEEL, 11)
    folk(b, 6, (-40, 40, -7, -2), 17.8, 4.8, 0.35, FRONT)
    glass(b, -42, 42, 0.5, 18.6, 31.0, 14)
    for q in (-28, 0, 28):
        b.box((q, 0.2, 17.8), (2.2, 1.2, 14), WHITE, rough=0.5)
    t = np.linspace(0, 1, 5)
    for lift, c in ((0, (0.66, 0.67, 0.69)), (1.4, WHITE)):
        skin(b, np.array([[(x, -9.5 + 28.5 * v, 34.0 - 4.0 * math.sin(v * 2.6) + 2.0 * v + lift) for x in np.linspace(-46, 46, 13)] for v in t]), lambda i, j: np.where((j % 4 == 1)[..., None], np.array(ORANGE), np.array(c)), rough=0.4, shade=0.95)
    sheet(b, (-46, -9.6), (46, -9.6), 33.4, 35.8, 6)
    for x in (-30, -10, 10, 30):
        b.bar((x, -7.8, 17.8), (x, -8.6, 33.6), 0.45, WHITE, 6)
    for x, c, s in ((-41, (BLUE, WHITE, BLUE), 0), (0, (WHITE, DARK), 1), (39, (SUN, DARK, SUN), 0)):
        flag(b, x, 4, 32, 14, c, 0.2, 0.48, s)


def trucks(b):
    patch(b, 96, 38, (0.20, 0.205, 0.215), 0.25, corner=12, edge=(0.60, 0.60, 0.58), pattern=3)
    put(b, (-14, 9, 0.25), rot(z=PI), lambda t: P.truck(t, 0, 0, 0, BLUE, SUN, 2), 1.18)
    put(b, (33, 2.5, 0.25), rot(z=FRONT + 0.16), lambda t: P.truck(t, 0, 0, 0, RED, WHITE, 5), 0.74)
    x0, x1 = -38, 8                                                      # a tent roof at the side of the long lorry
    X, T = np.linspace(x0, x1, 13), np.linspace(0, 1, 5)
    skin(b, [np.stack([X, 0 * X + 4.0 - 14.5 * v, 16.8 - 4.2 * v - 1.6 * math.sin(v * PI) + 0.7 * np.abs(np.sin((X - x0) / (x1 - x0) * PI * 3)) * v], 1) for v in T], lambda i, j: np.where((j % 4 < 2)[..., None], np.array(SUN), np.array(WHITE)), rough=0.7, shade=0.97)
    for x in np.linspace(x0, x1, 4):
        b.bar((x, -10.5, 0.2), (x, -10.5, 12.6), 0.32, WHITE, 6)
    b.quad([(x0, -10, 0.28), (x1, -10, 0.28), (x1, 4, 0.28), (x0, 4, 0.28)], (0.10, 0.17, 0.33), rough=0.9, pattern=3)
    for x, y in ((-30, -4), (-16, -5.4), (-3, -3.6)):
        b.lathe((x, y, 0.3), [(0.9, 0), (0.3, 0.4), (0.3, 3.6), (2.2, 3.7), (2.2, 4.0), (0, 4.02)], WHITE, 10, rough=0.4)
        guy(b, x - 3.0, y, 2.2, BLUE, NAVY, 0.0, "sit", 5.2)
        b.box((x - 3.0, y, 0.3), (1.5, 1.5, 1.9), DARK)
        guy(b, x + 2.6, y - 1.0, 0.3, (SUN, WHITE, BLUE)[int(x) % 3], JEANS, PI - 0.4, "hip", 5.3)
    b.box((14, 9, 0.25), (6, 6, 3), STEEL, rough=0.5)                    # a power box with a mast and a dish
    b.bar((14, 9, 3), (14, 9, 30), 0.4, WHITE, 6)
    for k in range(4):
        b.bar((14, 9, 26), (14 + 7 * math.cos(k * 1.57 + 0.8), 9 + 7 * math.sin(k * 1.57 + 0.8), 0.3), 0.07, DARK, 3)
    put(b, (14, 8.4, 24.5), rot(x=1.0), lambda t: (t.lathe((0, 0, 0), [(0, 0), (2.6, 0.5), (4.2, 1.6), (4.3, 1.8), (2.6, 0.8), (0, 0.3)], WHITE, 16, rough=0.4), t.bar((0, 0, 0), (0, 0, 3.0), 0.16, DARK, 4)))
    flag(b, 14, 9, 30, 0.1, (ORANGE, ORANGE, DARK), 0.2, 0.42, 0, base=False)
    for x, y, c in ((20, -11.5, RED), (23.4, -13.0, SUN), (44, -13.5, WHITE)):
        stack(b, x, y, 1.9, 3, c)
    P.feather(b, 46, -4, 0.0, TEAL, WHITE, 22)
    P.feather(b, -46, -10, 0.0, ORANGE, BLUE, 25)
    guy(b, 26.0, -13.0, 0.25, RED, NAVY, 0.6, "fwd", 5.4, WHITE)


def control(b):
    lawn(b, 58, 38, 0.4, wild=0.08)
    b.box((8, 5, 0.3), (38, 18, 13), CREAM, rough=0.8, pattern=4)
    b.box((8, 5, 13.3), (40, 20, 1.4), WHITE, rough=0.5, bottom=True)
    glass(b, 1, 25, -4.15, 3.0, 11.0, 7, DARK)
    b.box((12, -5.8, 11.4), (28, 4.2, 0.7), ORANGE, bottom=True, rough=0.4)
    door(b, -5.6, -4.0, 4.0, 8.0, BLUE)
    bx, by = -13, 5                                                      # the tower
    b.box((bx, by, 0), (13, 13, 44), WHITE, taper=0.84, rough=0.6, pattern=4)
    for k in range(6):
        window(b, bx + 2.0, by - 6.42 + 0.125 * k, 5 + 6 * k, 2.4, 3.8, DARK, None, False, False)
    f = lambda z: by - 6.5 + 1.04 * z / 44 - 0.08
    squares(b, bx - 3.0, f(4), 4, 3.6, 36, 2, 20, f(40) - f(4))
    b.lathe((bx, by, 43), [(7.6, 0), (12.0, 3.4), (12.4, 4.4)], (0.74, 0.74, 0.73), 8, smooth=False, turn=PI / 8, rough=0.5)
    b.lathe((bx, by, 47.4), [(11.4, 0), (13.0, 7.0)], (0.10, 0.19, 0.27), 8, smooth=False, turn=PI / 8, rough=0.06, coat=1.0)
    for k in range(8):
        a = PI / 8 + k * PI / 4
        b.bar((bx + 11.5 * math.cos(a), by + 11.5 * math.sin(a), 47.4), (bx + 13.1 * math.cos(a), by + 13.1 * math.sin(a), 54.4), 0.35, WHITE, 4)
    b.lathe((bx, by, 54.4), [(13.8, 0), (14.0, 1.2), (12.4, 1.9), (0, 2.6)], BLUE, 8, smooth=False, turn=PI / 8, rough=0.35, coat=0.6)
    b.bar((bx + 3, by, 56), (bx + 3, by, 61.5), 0.25, STEEL, 5)
    for z in (59, 60.4):
        b.bar((bx + 1.2, by, z), (bx + 4.8, by, z), 0.12, STEEL, 4)
    b.ball((bx - 4, by, 57.6), 1.6, WHITE, 8, rough=0.3)
    folk(b, 7, (-3, 25, -2, 9), 14.7, 4.8, 0.3, FRONT)
    railing(b, [(-4.5, -4.4), (27.4, -4.4), (27.4, 14)], 14.7, 2.6)
    for k in range(3):
        b.box((-5.6, -6.6 - 1.3 * k, 0.3), (6.5, 1.6, 1.5 - 0.5 * k), STONE, pattern=3)
    for x, y, r in ((4, -9, 2.4), (9.4, -9.6, 1.8), (14, -8.8, 2.6), (19.6, -9.4, 2.0)):
        flowers(b, x, y, r, (SUN, RED, WHITE), 0.35, 7)
    tree(b, 24.6, -11.0, 15, LEAF[1])
    guy(b, -1.0, -13.4, 0.4, ORANGE, WHITE, 2.2, "hip", 5.4, WHITE)


def hospitality(b):
    patch(b, 90, 38, (0.50, 0.46, 0.40), 0.4, corner=7, edge=(0.62, 0.60, 0.56), pattern=3)
    def deck(z, k, h, c):                                                # a floor with a round front
        a = np.linspace(0, 2 * PI, 41)
        r = (np.abs(np.cos(a)) ** 4 + np.abs(np.sin(a)) ** 4) ** -0.25
        q = lambda s, u: np.stack([38 * s * r * np.cos(a), 5 + 12.5 * s * r * np.sin(a), 0 * a + u], 1)
        skin(b, [q(k, z), q(k * 1.01, z + h)], c, rough=0.4, coat=0.3)
        for u, n in ((z, -1.0), (z + h, 1.0)):
            b.add(np.vstack([[(0, 5, u)], q(k, u)]), np.tile((0, 0, n), (42, 1)), [(0, i, i + 1) for i in range(1, 41)], (0.52, 0.34, 0.18) if n > 0 else WHITE, rough=0.7, pattern=3 if n > 0 else 0)
        return q
    q = deck(12.0, 1.0, 1.8, WHITE)
    for s, z0, z1 in ((0.92, 0.4, 12.0), (0.88, 13.8, 25.0)):
        net = [q(s, z0), q(s, z1)]
        P1 = np.array(net)
        skin(b, P1, lambda i, j: np.where((j % 2 == 0)[..., None], np.array((0.055, 0.105, 0.145)), np.array((0.040, 0.075, 0.105))), rough=0.06, coat=1.0, shade=0.95)
        for j in range(0, 40, 2):
            b.bar(net[0][j], net[1][j], 0.26, WHITE, 4)
    q = deck(25.0, 1.0, 1.8, WHITE)
    skin(b, [q(1.012, 25.3), q(1.012, 26.4)], TEAL, rough=0.4)
    for j in range(20, 41, 2):
        b.bar(q(0.97, 26.8)[j], q(0.97, 29.6)[j], 0.14, STEEL, 3)
        if j < 40:
            b.bar(q(0.97, 29.6)[j], q(0.97, 29.6)[j + 2], 0.16, STEEL, 4)
    for x, y, h, c in ((-26, 2, 13, ORANGE), (-12, 6, 15, WHITE), (24, 1, 13, SUN)):
        parasol(b, x, y, 26.8, h, 6.0, c, WHITE if c is not WHITE else ORANGE, 12)
        b.lathe((x, y, 30), [(2, 0), (2, 0.3), (0, 0.32)], WHITE, 9)
    b.box((8, 10, 26.8), (16, 9, 9), WHITE, rough=0.5)                   # the bar on the roof
    glass(b, 1, 15, 5.4, 28.0, 34.4, 4, DARK, False)
    b.box((8, 8.5, 35.8), (20, 14, 1.0), TEAL, bottom=True, rough=0.4)
    flag(b, 14, 10, 36.8, 9, (WHITE, TEAL, WHITE), 0.2, 0.45)
    folk(b, 10, (-32, 32, -3.5, 2), 26.8, 4.8, 0.3, FRONT)
    for k in range(6):                                                   # steps to the door
        b.box((0, -8.6 - 1.0 * k, 0.4), (16 + 1.2 * k, 2.4, 2.4 - 0.4 * k), (0.62, 0.60, 0.56))
    b.box((0, -8.2, 2.8), (7.6, 0.6, 7.6), DARK, rough=0.4)
    b.quad([(-3.2, -8.55, 2.9), (3.2, -8.55, 2.9), (3.2, -8.55, 9.8), (-3.2, -8.55, 9.8)], (0.85, 0.62, 0.32), rough=0.1, coat=1.0)
    b.quad([(-0.2, -8.6, 2.9), (0.2, -8.6, 2.9), (0.2, -8.6, 9.8), (-0.2, -8.6, 9.8)], DARK)
    for x in (-13.5, 13.5, -24, 24):
        b.lathe((x, -11.6, 0.4), [(1.6, 0), (2.2, 2.6), (1.9, 2.6), (0, 2.4)], WHITE, 9, rough=0.5)
        b.cylinder((x, -11.6, 2.4), 0.25, 3.0, WOOD, 5)
        b.ball((x, -11.6, 7.4), 2.7, LEAF[0], 9, bumps=0.08, pattern=21, rough=0.9)
    guy(b, -7, -14.6, 0.4, RED, KHAKI, PI / 2, "hip", 5.3)
    guy(b, 7.4, -13.8, 0.4, SUN, JEANS, 2.2, "one", 5.2, WHITE)


def stand_open(b):
    old = P.flag
    P.flag = lambda b, x, y, z, h, colors, size=1.0, **k: old(b, x, y, z, h, colors, 0.15 if x < 20 else PI - 0.15, 0.75, int(abs(x) < 20))
    try:
        P.stand(b, 0, -13, FRONT, 90, 5, [RED, WHITE], False)
    finally:
        P.flag = old
    patch(b, 96, 38, (0.30, 0.30, 0.31), 0.25, at=(0, 2), corner=14, edge=(0.6, 0.6, 0.58))
    b.box((0, -13.2, 0), (90, 0.5, 8.0), WHITE)
    sheet(b, (-45, -13.5), (45, -13.5), 0.8, 7.2, 4)
    for x in (-45.6, 45.6):
        b.box((x, 2, 0), (1.2, 31, 9), BLUE, rough=0.5)
    b.box((0, 17.6, 0), (91, 1, 33), (0.45, 0.46, 0.48))


def stand_sails(b):
    old, P.flag = P.flag, lambda *a, **k: None
    try:
        P.stand(b, 0, -8, FRONT, 72, 4, [BLUE, SUN], False)
    finally:
        P.flag = old
    lawn(b, 88, 38, 0.35, at=(0, 0), wild=0.07)
    b.box((0, -8.2, 0), (72, 0.5, 8.0), WHITE)
    squares(b, 0, -8.5, 4.6, 72, 3.0, 36, 2)
    b.quad([(-36, -8.5, 0.6), (36, -8.5, 0.6), (36, -8.5, 4.5), (-36, -8.5, 4.5)], ORANGE, rough=0.5)
    for k, x in enumerate((-25, 0, 25)):                                 # cloth roofs with a high point on a mast
        a, top = np.linspace(0, 2 * PI, 17), (49, 55, 47)[k]
        r = (np.abs(np.cos(a)) ** 6 + np.abs(np.sin(a)) ** 6) ** (-1 / 6)
        low = 31.0 + 4.0 * np.cos(4 * a + PI) * 0.6 + 3.0 * np.sin(a)
        net = [np.stack([x + 13.6 * s * r * np.cos(a), 4 + 14.5 * s * r * np.sin(a), low + (top - low) * u], 1) for s, u in ((1.0, 0.0), (0.72, 0.16), (0.45, 0.38), (0.22, 0.66), (0.05, 1.0))]
        skin(b, net[::-1], lambda i, j, k=k: np.where((i == 3)[..., None], np.array((ORANGE, TEAL, ORANGE)[k]), np.array(WHITE)), rough=0.6, shade=0.97)
        b.bar((x, 4, 26), (x, 4, top + 3), 0.5, STEEL, 6)
        b.bar((x - 13.0, 15.8, 0), (x - 13.0, 15.8, 32), 0.5, WHITE, 6)
        b.bar((x - 12.6, -9.4, 0), (x - 12.6, -9.4, 29.6), 0.45, WHITE, 6)
    b.bar((38, 15.8, 0), (38, 15.8, 32), 0.5, WHITE, 6)
    b.bar((37.6, -9.4, 0), (37.6, -9.4, 29.6), 0.45, WHITE, 6)
    flag(b, 0, 4, 52, 7.0, (WHITE, DARK), 0.2, 0.4, 1)
    for i, x in enumerate((-30, -19, -7, 8, 20, 31)):
        guy(b, x, -12.6 - (i % 2), 0.4, P.TEAMS[i][0], (JEANS, KHAKI)[i % 2], b.rng.uniform(-3, 3), ("hip", "down", "one")[i % 3], 5.2, (None, SUN)[i % 2])
    for x in (-39.5, 40.2):
        tree(b, x, -9, 17, LEAF[1])


def house(b, x, y, w, d, h, rh, wall, tiles, along=True, cols=2, floors=2, shut=None, frame=WHITE, beams=False, door_at=0, door_c=WOOD, chimney=0.3, foot=7.6, trim=None):
    """An old house; y = its front"""
    b.box((x, y + d / 2, 0), (w, d, h), wall, rough=0.9, pattern=4)
    b.box((x, y + d / 2, 0), (w + 0.5, d + 0.5, 1.5), STONE, pattern=3, rough=0.9)
    roof(b, x, y + d / 2, w, d, h, rh, tiles, wall, along)
    step = (h - foot - 0.4) / max(floors - 1, 1)
    X = x + (np.arange(cols) - (cols - 1) / 2) * (w - 2) / cols
    for k in range(floors):
        for i, u in enumerate(X):
            if k == 0 and i == door_at:
                door(b, u, y, 3.6, 7.0, door_c, frame)
                continue
            window(b, u, y, 2.6 if k == 0 else foot + 1.2 + step * (k - 1), 2.7, min(4.0, step - 2.2) if k else 3.8, frame, shut if k else None)
    if not along:
        window(b, x, y, h + rh * 0.18, 2.4, 3.2, frame, shut)
    if beams:
        c, o = (0.085, 0.045, 0.022), 0.07
        for z in (foot, h - 0.9):
            b.box((x, y - 0.12, z - 0.4), (w + 0.2, 0.35, 0.8), c, bottom=True, rough=0.8)
        for u in np.linspace(x - w / 2 + 0.4, x + w / 2 - 0.4, cols + 1):
            b.box((u, y - 0.12, foot), (0.75, 0.35, h - foot - 0.4), c, rough=0.8)
        for s in (-1, 1):
            b.bar((x + s * (w / 2 - 0.6), y - 0.10, foot + 0.4), (x + s * (w / 2 - 3.2), y - 0.10, foot + step - 1.0), 0.3, c, 4)
    elif trim is not None:
        for z in (foot, h - 0.5):
            b.box((x, y - 0.15, z), (w + 0.4, 0.6, 0.6), trim, bottom=True, rough=0.7)
    if chimney is not None:
        u = x + chimney * w
        z = h + rh * (0.25 if along else 0.2)
        b.box((u, y + d * 0.62, z), (2.4, 2.4, rh * 0.95), BRICK, rough=0.9, pattern=3)
        b.box((u, y + d * 0.62, z + rh * 0.95), (3.0, 3.0, 0.6), STONE, bottom=True)


def village(b):
    patch(b, 98, 39, (0.40, 0.37, 0.32), 0.35, corner=9, edge=(0.55, 0.53, 0.48), pattern=3)
    RT, DT = (0.44, 0.115, 0.050), (0.115, 0.095, 0.085)
    house(b, -35, 0, 23, 16, 19, 11, (0.80, 0.72, 0.55), RT, True, 3, 2, (0.05, 0.22, 0.13), WHITE, False, 1, (0.05, 0.22, 0.13), 0.28, trim=WHITE)
    house(b, -12.6, -1.5, 19.5, 17, 27, 14, (0.82, 0.78, 0.68), DT, False, 2, 3, None, WHITE, True, 0, RED, 0.25)
    house(b, 9.6, 0, 22, 16, 23, 11, (0.20, 0.36, 0.50), RT, True, 3, 3, WHITE, WHITE, False, 2, SUN, -0.32, trim=WHITE)
    house(b, 34.4, -1.0, 23, 17, 17, 15, (0.70, 0.30, 0.13), DT, False, 3, 2, CREAM, CREAM, False, 1, TEAL, 0.27, trim=CREAM)
    awning(b, 1.0, 11.8, 0.0, 8.0, 3.6, 1.2, RED, WHITE, 8)            # a shop under the blue house
    for x, c in ((2.6, SUN), (5.4, ORANGE), (8.2, LEAF[1])):
        b.box((x, -2.6, 0.3), (2.4, 1.8, 2.2), WOOD, rough=0.8)
        b.ball((x, -2.6, 2.4), 1.0, c, 6, squash=0.6, bumps=0.1)
    fence(b, -47, -29, -9.5, 5.0, WHITE)
    lawn(b, 19, 9, 0.6, at=(-38, -4.6), wild=0.05)
    flowers(b, -43, -5.6, 2.2, (RED, WHITE, SUN), 0.6, 7)
    flowers(b, -32.6, -6.4, 1.8, (SUN, WHITE), 0.6, 6)
    lamp(b, -20.5, -10.0, 15)
    lamp(b, 21.4, -10.0, 15)
    car(b, -5.5, -11.6, 0.35, 0.03, TEAL, 1.75)
    bench(b, 31, -8.8, 0.0, 8.0)
    tree(b, 43.6, -9.0, 18, LEAF[1])
    guy(b, 9.4, -7.4, 0.35, WHITE, JEANS, PI / 2 + 0.3, "fwd", 5.2)
    guy(b, 14.0, -10.0, 0.35, ORANGE, NAVY, 2.8, "one", 5.3, SUN)
    X = np.linspace(-20, 21, 2)
    P.bunting(b, (-20.5, -9.9, 13.4), (21.4, -9.9, 13.4), 3.2, [RED, WHITE, SUN, BLUE], 4.0)


def town_hall(b):
    lawn(b, 66, 39, 0.4, wild=0.08)
    st, dk = (0.62, 0.55, 0.42), (0.10, 0.20, 0.19)
    b.box((9, 6, 0.2), (34, 18, 18), st, rough=0.9, pattern=4)
    roof(b, 9, 6, 34, 18, 18.2, 12, (0.36, 0.10, 0.05), st, True, n=7)
    for k in range(4):                                                   # high windows with round tops
        x = -2.0 + 7.2 * k
        window(b, x, -3.0, 4.5, 3.0, 7.5, WHITE, None, True, True)
        disc(b, np.array((x, -3.12, 12.0)), np.array((0, -1.0, 0)), 1.72, WHITE, 12)
        disc(b, np.array((x, -3.18, 12.0)), np.array((0, -1.0, 0)), 1.5, (0.07, 0.12, 0.16), 12, rough=0.08, coat=1.0)
    for x in np.arange(-5.6, 27, 7.2):
        b.box((x, -3.4, 0.2), (1.2, 1.2, 16.0), np.array(st) * 1.12, taper=0.8, rough=0.8)
    tx, ty = -15, 1.5                                                    # the tower with a clock
    b.box((tx, ty, 0.2), (13, 13, 33), st, rough=0.9, pattern=4)
    for z in (13.5, 24.5, 33.0):
        b.box((tx, ty, z), (14.2, 14.2, 1.0), np.array(st) * 1.2, bottom=True, rough=0.8)
    for s in (-1, 1):
        for q in (-1, 1):
            b.box((tx + 6.2 * s, ty + 6.2 * q, 0.2), (1.6, 1.6, 33), np.array(st) * 1.12, rough=0.8)
    disc(b, np.array((tx, ty - 6.7, 29.2)), np.array((0, -1.0, 0)), 3.9, GOLD, 24, metal=1.0, rough=0.3)
    disc(b, np.array((tx, ty - 6.8, 29.2)), np.array((0, -1.0, 0)), 3.5, (0.82, 0.80, 0.74), 24, rough=0.3)
    for k in range(12):
        a = k * PI / 6
        b.bar((tx + 2.7 * math.sin(a), ty - 6.85, 29.2 + 2.7 * math.cos(a)), (tx + 3.2 * math.sin(a), ty - 6.85, 29.2 + 3.2 * math.cos(a)), 0.13, DARK, 3)
    b.bar((tx, ty - 6.95, 29.2), (tx + 1.3, ty - 6.95, 30.7), 0.22, DARK, 4)
    b.bar((tx, ty - 6.95, 29.2), (tx - 1.9, ty - 6.95, 31.3), 0.16, DARK, 4)
    for s in (-1, 1):                                                    # the open room of the bell
        for q in (-1, 1):
            b.box((tx + 4.6 * s, ty + 4.6 * q, 34), (1.7, 1.7, 7.4), WHITE, rough=0.7)
    b.lathe((tx, ty, 35.6), [(2.6, 0), (2.2, 0.8), (1.5, 2.6), (0.7, 3.8), (0, 4.0)], GOLD, 10, metal=1.0, rough=0.35)
    b.bar((tx, ty, 39.4), (tx, ty, 41.5), 0.2, DARK, 4)
    b.box((tx, ty, 41.4), (12.4, 12.4, 0.9), np.array(st) * 1.2, bottom=True, rough=0.8)
    b.lathe((tx, ty, 42.3), [(8.4, 0), (5.2, 3.6), (3.0, 9.6), (0.25, 17.2)], dk, 8, smooth=False, turn=PI / 8, rough=0.5)
    b.ball((tx, ty, 59.8), 0.8, GOLD, 7, metal=1.0, rough=0.2)
    window(b, tx, ty - 6.5, 16.4, 3.2, 6.0, WHITE)
    door(b, tx, ty - 6.5, 5.4, 9.4, (0.22, 0.07, 0.03), WHITE)
    for k in range(3):
        b.box((tx, ty - 8.2 - 1.2 * k, 0.2), (9 + 1.6 * k, 2.2, 1.6 - 0.5 * k), STONE, pattern=3)
    b.ribbon([(tx, -10.4), (tx + 1.0, -14.0), (tx + 3.5, -18.4)], 6.0, (0.52, 0.45, 0.33), 0.46, pattern=3)
    for x, y, h in ((28.6, -4.0, 20), (-28.4, 5, 24), (27.6, 12, 27)):
        tree(b, x, y, h)
    for k in range(5):
        flowers(b, 0.5 + 5.4 * k, -7.2, 1.9, ((RED, SUN), (WHITE, ORANGE))[k % 2], 0.35, 5)
    bench(b, 9, -12.4, 0.0, 9)
    guy(b, 10.8, -12.7, 2.0, TEAL, JEANS, FRONT, "sit", 5.2)
    guy(b, -6.0, -13.8, 0.4, RED, KHAKI, 0.4, "down", 5.3)
    guy(b, -3.4, -13.4, 0.4, SUN, NAVY, PI - 0.3, "hip", 3.8)


def ridge_tent(b, x, y, w, l, h, turn, c, d):
    """A small tent that is open at its front"""
    def draw(t):
        t.quad([(-w / 2, -l / 2, 0), (-w / 2, l / 2, 0), (0, l / 2, h), (0, -l / 2, h)], c, rough=0.8, shade=0.97)
        t.quad([(w / 2, -l / 2, 0), (w / 2, l / 2, 0), (0, l / 2, h), (0, -l / 2, h)], np.array(c) * 0.9, rough=0.8, shade=0.97)
        for e in (-1, 1):
            t.quad([(e * w / 2, -l * 0.62, 0), (e * w / 2, l * 0.6, 0), (e * w * 0.44, l * 0.6, h * 0.13), (e * w * 0.44, -l * 0.62, h * 0.13)], d, rough=0.8, shade=0.97)
            t.bar((e * w * 0.5, -l / 2, h * 0.02), (e * w * 0.72, -l * 0.7, 0), 0.06, WHITE, 3)
        t.add([(-w / 2, l / 2, 0), (w / 2, l / 2, 0), (0, l / 2, h)], np.tile((0, 1.0, 0), (3, 1)), [(0, 1, 2)], c)
        t.add([(-w / 2, -l * 0.44, 0), (w / 2, -l * 0.44, 0), (0, -l * 0.44, h)], np.tile((0, -1.0, 0), (3, 1)), [(0, 1, 2)], (0.05, 0.045, 0.04))
        for e in (-1, 1):
            t.add([(e * w / 2, -l * 0.46, 0), (e * w * 0.2, -l * 0.52, 0), (0, -l * 0.47, h)], np.tile((0, -1.0, 0), (3, 1)), [(0, 1, 2)], d, rough=0.8)
        t.bar((0, -l * 0.53, h), (0, l * 0.52, h), 0.14, WHITE, 4)
    put(b, (x, y, 0.4), rot(z=turn), draw)


def camping(b):
    lawn(b, 98, 39, 0.4, wild=0.08)
    ridge_tent(b, -39, -3, 11, 12, 8.5, 0.35, ORANGE, SUN)
    ridge_tent(b, -9.5, 6, 12, 13, 9.5, -0.25, BLUE, WHITE)
    ridge_tent(b, 41, -5, 10, 11, 8.0, -0.4, RED, WHITE)
    a = np.linspace(0, 2 * PI, 17)                                       # a round one
    rad = np.array((6.4, 6.2, 5.0, 2.8, 0.05))
    skin(b, [np.stack([-24.5 + r * np.cos(a), 1 + r * np.sin(a), 0 * a + z], 1) for r, z in zip(rad, (0.4, 2.8, 5.8, 7.6, 8.2))][::-1], lambda i, j: np.where((j % 4 < 2)[..., None], np.array(TEAL), np.array(SUN)), rough=0.7, shade=0.97)
    b.add([(-24.5 + 3.2 * math.cos(q), 1 - 6.25 + 0.1 * abs(math.cos(q)), 0.4 + 5.2 * max(math.sin(q), 0)) for q in np.linspace(0, PI, 8)], np.tile((0, -1.0, 0.3), (8, 1)), [(0, i, i + 1) for i in range(1, 7)], (0.05, 0.045, 0.04))
    b.box((13, 7, 2.2), (21, 9, 9.6), WHITE, rough=0.35, coat=0.6, taper=0.94, bottom=True)                                     # a caravan
    b.box((13, 7, 11.8), (17, 7, 0.8), (0.7, 0.7, 0.7), rough=0.4)
    b.box((13, 7, 3.6), (21.2, 9.2, 1.4), ORANGE, taper=0.99, bottom=True, rough=0.35)
    for x in (6.6, 18.4):
        window(b, x, 2.55, 6.6, 4.4, 3.0, (0.55, 0.56, 0.58), None, False, False)
    door(b, 12.6, 2.45, 3.2, 8.4, CREAM, STEEL)
    wheel(b, (13, 2.9, 2.0), (0, -1, 0), 2.0, 1.2, STEEL, 11)
    b.bar((23.4, 7, 2.6), (27, 7, 1.6), 0.35, STEEL, 5)
    awning(b, 3.6, 22.4, 2.4, 11.4, 7.0, 2.2, SUN, WHITE, 10)
    for x in (3.8, 22.2):
        b.bar((x, -4.6, 0.4), (x, -4.6, 9.2), 0.18, STEEL, 4)
    put(b, (33.5, 9.5, 0.4), rot(z=PI + 0.12), lambda t: van(t, TEAL, WHITE))
    for k in range(9):                                                   # a camp fire
        q = k * 2 * PI / 9
        b.ball((-31 + 2.6 * math.cos(q), -10.5 + 2.6 * math.sin(q), 0.6), 0.7, STONE, 5, bumps=0.2)
    for q in range(4):
        b.bar((-31 + 1.5 * math.cos(q * 1.6), -10.5 + 1.5 * math.sin(q * 1.6), 0.6), (-31, -10.5, 2.4), 0.3, WOOD, 5)
    for q, h, c in ((0.0, 3.6, (2.6, 0.75, 0.08)), (2.1, 2.9, (2.8, 1.2, 0.15)), (4.2, 2.5, (2.6, 0.55, 0.05))):
        b.lathe((-31 + 0.5 * math.cos(q), -10.5 + 0.5 * math.sin(q), 0.8), [(0.3, 0), (0.75, 0.7), (0.0, h)], c, 6, pattern=255)
    for x, y, t, c, hat in ((-37.0, -11.5, 0.1, BLUE, None), (-25.6, -9.4, PI + 0.2, RED, SUN), (7.0, -2.6, 0.2, TEAL, None), (18.6, -2.6, PI, ORANGE, WHITE)):
        b.box((x, y, 0.4), (1.7, 1.7, 1.8), WOOD, t)
        guy(b, x, y, 2.2, c, JEANS, t, "sit", 5.2, hat)
    b.lathe((12.8, -2.8, 0.4), [(1.0, 0), (0.3, 0.4), (0.3, 3.4), (2.6, 3.5), (2.6, 3.8), (0, 3.82)], WHITE, 10)
    for x in (24.5, 33.8):                                               # a line with washing
        b.bar((x, -8.5, 0.4), (x, -8.5, 9.0), 0.25, WOOD, 5)
    b.bar((24.5, -8.5, 8.8), (33.8, -8.5, 8.8), 0.07, WHITE, 3)
    for x, w, h, c in ((26.2, 2.0, 3.4, RED), (28.8, 2.4, 4.4, WHITE), (31.7, 2.2, 3.0, SUN)):
        b.quad([(x - w / 2, -8.7, 8.8 - h), (x + w / 2, -8.3, 8.8 - h), (x + w / 2, -8.5, 8.8), (x - w / 2, -8.5, 8.8)], c, rough=0.9, shade=0.97)
    for x, y, h in ((-46, 8, 20), (-35, 13, 22), (2, 14, 21), (46, 6, 19)):
        tree(b, x, y, h)
    flag(b, -17.0, -5.5, 0.4, 17, (WHITE, DARK), 0.2, 0.5, 1)


def van(t, c, d):
    """A small camping bus that looks to +x"""
    side = np.array([(-8, 1.4), (7.6, 1.4), (8.4, 2.2), (8.3, 5.0), (7.0, 9.4), (6.0, 10.0), (-7.2, 10.0), (-8.2, 9.0)])
    wide = np.where(side[:, 1] > 6, 3.3, 3.8)
    lo = np.array([(-8.1, 5.0), (8.3, 5.0)])
    skin(t, [[(x, s * w, z) for (x, z), w in zip(np.vstack([side, side[:1]]), np.append(wide, wide[0]))] for s in (-1, 1)], d, rough=0.3, coat=0.7)
    for s in (-1, 1):
        t.add([(x, s * w, z) for (x, z), w in zip(side, wide)], np.tile((0, s, 0.1), (8, 1)), [(0, i, i + 1) for i in range(1, 7)], d, rough=0.3, coat=0.7)
        t.quad([(-8.15, s * 3.86, 1.5), (8.0, s * 3.86, 1.5), (8.35, s * 3.86, 5.0), (-8.15, s * 3.86, 5.0)], c, rough=0.3, coat=0.7)
        for x0, x1 in ((-7.0, -3.4), (-2.8, 1.0), (1.6, 6.2)):
            t.quad([(x0, s * 3.80, 5.7), (x1, s * 3.80, 5.7), (x1 - (0.6 if x1 > 5 else 0), s * 3.52, 8.9), (x0, s * 3.52, 8.9)], GLASS, rough=0.08, coat=1.0)
        for x in (-5.0, 5.0):
            wheel(t, (x, s * 3.4, 1.6), (0, s, 0), 1.6, 1.2, WHITE, 10)
        t.ball((8.3, s * 2.6, 3.8), 0.7, (0.9, 0.86, 0.75), 7, rough=0.1, coat=1.0)
    t.quad([(8.36, -3.7, 1.6), (8.36, 3.7, 1.6), (8.45, 3.7, 4.8), (8.45, -3.7, 4.8)], c, rough=0.3, coat=0.7)
    t.quad([(8.2, -3.1, 5.6), (8.2, 3.1, 5.6), (7.25, 2.9, 9.0), (7.25, -2.9, 9.0)], GLASS, rough=0.08, coat=1.0)
    t.box((-1, 0, 10.0), (9, 4.6, 0.5), WOOD, bottom=True)
    t.box((-2.6, 0.2, 10.5), (4.2, 3.0, 2.0), RED, 0.1, rough=0.6)
    t.box((1.8, -0.4, 10.5), (2.4, 3.0, 1.5), SUN, -0.1, rough=0.6)


def kart_yard(b):
    lawn(b, 98, 39, 0.35, wild=0.06)
    a = np.linspace(0, 2 * PI, 49)
    line = lambda k: np.stack([(35 + k) * np.cos(a) * (1 + 0.04 * np.cos(2 * a)), -2 + (12.5 + k) * np.sin(a) - 3.0 * np.cos(2 * a) * 0.8, 0 * a + 0.42], 1)
    skin(b, [line(-5.2), line(0), line(5.2)], np.array(TAR) * 1.3, rough=0.75, shade=1.0, pattern=3)
    skin(b, [line(5.2) + (0, 0, 0.03), line(6.6) + (0, 0, 0.35)], lambda i, j: np.where((j % 2 == 0)[..., None], np.array(RED), np.array(WHITE)), rough=0.6, shade=1.0)
    skin(b, [line(-6.4) + (0, 0, 0.35), line(-5.2) + (0, 0, 0.03)], lambda i, j: np.where((j % 2 == 0)[..., None], np.array(BLUE), np.array(WHITE)), rough=0.6, shade=1.0)
    m, d = line(0), np.gradient(line(0), axis=0)
    for k, (i, off, c, s) in enumerate(((37, -1.2, RED, WHITE), (33, 1.6, SUN, DARK), (28, -1.0, BLUE, WHITE), (42, 1.2, ORANGE, BLUE))):
        n = np.array((-d[i, 1], d[i, 0])) / np.hypot(*d[i, :2])
        kart(b, m[i, 0] + n[0] * off, m[i, 1] + n[1] * off, math.atan2(d[i, 1], d[i, 0]), c, s, z=0.44, size=1.0)
    b.box((-12, 3.0, 0.3), (18, 8, 9), (0.70, 0.30, 0.12), rough=0.8)    # the hut in the middle
    b.box((-12, 2.0, 9.3), (21, 11.5, 0.8), WHITE, bottom=True, rough=0.5)
    b.box((-12, -3.6, 9.3), (21.2, 0.4, 1.2), DARK, bottom=True)
    glass(b, -19, -8.4, -1.12, 3.2, 8.0, 3, WHITE)
    door(b, -5.4, -1.0, 3.4, 7.4, SUN)
    squares(b, -12, 0.4, 10.1, 14, 3.6, 10, 3)
    b.box((-12, 0.8, 10.1), (14.4, 0.5, 3.9), DARK)
    for x, c, s in ((-23.5, (SUN, SUN, SUN), 0), (0.5, (WHITE, DARK), 1), (13.0, (ORANGE, WHITE, ORANGE), 0)):
        flag(b, x, 2.5, 0.3, 19, c, 0.15, 0.5, s)
    for x, y, c in ((9, 1.5, RED), (12.2, 2.6, WHITE), (15.4, 1.4, RED)):
        stack(b, x, y, 1.7, 2, c, 8)
    guy(b, 3.6, 0.0, 0.35, ORANGE, NAVY, FRONT, "one", 5.2, SUN)
    guy(b, -1.4, -1.6, 0.35, BLUE, JEANS, FRONT + 0.4, "up", 4.0)
    for x, y, h in ((-42, 13, 18), (41, 13, 20)):
        tree(b, x, y, h)


def park(b):
    lawn(b, 98, 39, 0.45, wild=0.08)
    a = np.linspace(0, 2 * PI, 41)                                       # a pond with stones at its edge
    e = 1 + 0.10 * np.sin(2 * a + 0.8) + 0.07 * np.sin(3 * a + 2)
    ring = lambda k, z: np.stack([14 + 19 * k * e * np.cos(a), 1 + 9.5 * k * e * np.sin(a), 0 * a + z], 1)
    skin(b, [ring(1.07, 0.45), ring(1.0, 0.80), ring(0.93, 0.50)], (0.50, 0.44, 0.33), rough=0.95, pattern=3, shade=0.95)
    b.add(np.vstack([[(14, 1, 0.56)], ring(0.95, 0.56)]), np.tile((0, 0, 1.0), (42, 1)), [(0, i, i + 1) for i in range(1, 41)], np.vstack([[(0.02, 0.12, 0.17)], np.tile((0.05, 0.25, 0.27), (41, 1))]), rough=0.06, coat=1.0, shade=1.0)
    for k in range(9):
        i = int(b.rng.integers(40))
        b.ball(ring(1.03, 0.8)[i], b.rng.uniform(0.9, 1.8), STONE, 6, squash=0.6, bumps=0.2, rough=0.9)
    for k in range(5):                                                   # leaves on the water, reeds
        q = k * 1.3
        disc(b, np.array((20 + 6 * math.cos(q), 3 + 3.0 * math.sin(q), 0.62)), np.array((0, 0, 1.0)), 1.1, LEAF[1], 8)
    for k in range(12):
        x, y = 30.4 + b.rng.uniform(-2, 1.5), 3 + b.rng.uniform(-3, 3)
        b.bar((x, y, 0.5), (x + b.rng.uniform(-0.6, 0.6), y, b.rng.uniform(5, 8)), 0.12, LEAF[0], 3)
        if k % 2:
            b.bar((x, y, 5.0), (x, y, 6.6), 0.32, (0.20, 0.09, 0.03), 5)
    t = np.linspace(0, 1, 11)                                            # a wooden bridge
    X, Z = -7 + 24 * t - 2, 0.6 + 4.2 * np.sin(t * PI)
    skin(b, [np.stack([X + 0 * t, -4.6 + 0.25 * X * 0 + 5.0 * s + 0 * t, Z], 1) for s in (-0.5, 0.5)], lambda i, j: np.where((j % 2 == 0)[..., None], np.array(WOOD) * 1.4, np.array(WOOD) * 1.15), rough=0.8, shade=1.0)
    for s in (-1, 1):
        for i in range(10):
            p, q = np.array((X[i], -4.6 + 2.5 * s, Z[i])), np.array((X[i + 1], -4.6 + 2.5 * s, Z[i + 1]))
            b.quad([p - (0, 0, 0.7), q - (0, 0, 0.7), q + (0, 0, 0.1), p + (0, 0, 0.1)], RED, rough=0.6)
            b.bar(p + (0, 0, 2.8), q + (0, 0, 2.8), 0.22, RED, 4, rough=0.5)
            b.bar(p, p + (0, 0, 2.9), 0.18, RED, 4, rough=0.5)
    for way in ([(-44, -9), (-34, -12.5), (-22, -11.5), (-14, -7), (-8.6, -4.6)], [(14.8, -4.6), (22, -10), (34, -13), (45, -10)]):
        b.ribbon(way, 4.2, (0.56, 0.47, 0.32), 0.5, pattern=3)
    guy(b, 3.0, -4.6, 4.7, SUN, JEANS, FRONT, "one", 5.2)
    guy(b, 7.4, -4.4, 4.2, TEAL, KHAKI, FRONT + 0.4, "hip", 4.0, RED)
    X, Y = np.meshgrid(np.linspace(-34, -25, 7), np.linspace(-5, 2, 6))  # a picnic
    skin(b, np.stack([X, Y, 0 * X + 0.62], 2), lambda i, j: np.where(((i + j) % 2 == 0)[..., None], np.array(RED), np.array(WHITE)), rough=0.9, shade=1.0)
    for x, y, q, c, hat in ((-32.6, -3.2, 0.5, BLUE, None), (-26.4, -0.6, PI - 0.2, ORANGE, WHITE), (-30.4, 1.0, FRONT, WHITE, None)):
        guy(b, x, y, 1.0, c, JEANS, q, "sit", 5.0, hat, legs=False)
        b.bar((x, y, 0.95), (x + 2.6 * math.cos(q), y + 2.6 * math.sin(q), 0.95), 0.6, JEANS, 5)
    b.box((-29.0, -1.8, 0.6), (2.4, 1.6, 1.4), (0.50, 0.28, 0.10), 0.3, pattern=3)
    b.bar((-29.9, -1.8, 2.0), (-29.0, -1.8, 3.0), 0.12, WOOD, 4)
    b.bar((-29.0, -1.8, 3.0), (-28.1, -1.8, 2.0), 0.12, WOOD, 4)
    for x, y, h, c in ((-42, 6, 22, LEAF[0]), (-30, 12, 21, LEAF[1]), (-16, 10, 20, LEAF[3]), (38, 9, 22, LEAF[1])):
        tree(b, x, y, h, c)
    for k in range(3):
        b.cone((44 - 5 * k, 12 + 2 * (k % 2), 0.4 + 3 * 0), 3.8, 17 - 3 * k, (0.045, 0.14, 0.04), 10, pattern=21, rough=0.9)
    bench(b, 38, -6.6, 0.2, 8.6)
    lamp(b, -19, -14, 13)
    for x, y, q in ((10, 3, 0.4), (13.6, 1.6, 0.9), (8.2, 0.6, 2.8)):     # ducks
        b.ball((x, y, 1.0), 1.0, WHITE, 7, squash=0.65, rough=0.7)
        b.ball((x + 0.8 * math.cos(q), y + 0.8 * math.sin(q), 2.0), 0.5, (0.04, 0.17, 0.08), 6)
        b.cone((x + 1.2 * math.cos(q), y + 1.2 * math.sin(q), 1.8), 0.2, 0.3, ORANGE, 4)


def big_wheel(b):
    patch(b, 62, 34, (0.44, 0.40, 0.34), 0.4, corner=6, edge=(0.60, 0.58, 0.54), pattern=3)
    c, R = np.array((0, 3.0, 33.0)), 24.0
    a = np.linspace(0, 2 * PI, 25)
    for y in (-2.6, 2.6):
        p = [c + (R * math.cos(q), y, R * math.sin(q)) for q in a]
        s = [c + (R * 0.62 * math.cos(q), y, R * 0.62 * math.sin(q)) for q in a]
        for i in range(24):
            b.bar(p[i], p[i + 1], 0.55, WHITE, 5, rough=0.4)
            if i % 2 == 0:
                b.bar(c + (0, y, 0), p[i], 0.26, WHITE, 4, rough=0.4)
                b.bar(s[i], s[i + 2], 0.24, SUN, 4, rough=0.4)
    for i in range(0, 24, 2):
        q = c + (R * math.cos(a[i]), 0, R * math.sin(a[i]))
        b.bar(q - (0, 3.0, 0), q + (0, 3.0, 0), 0.3, DARK, 5)
        k, low = (RED, SUN, BLUE, WHITE, ORANGE, TEAL)[i // 2 % 6], q - (0, 0, 4.9)
        b.lathe(low, [(1.2, 0), (2.4, 0.7), (2.5, 2.2)], k, 9, rough=0.35, coat=0.6)
        b.lathe(low + (0, 0, 4.0), [(2.8, 0), (1.6, 0.7), (0, 1.0)], k, 9, rough=0.35, coat=0.6)
        for u in (-1.9, 1.9):
            b.bar(low + (u, -0.8, 2.1), low + (u, -0.8, 4.1), 0.14, WHITE, 3)
        b.ball(low + (0.3, -0.4, 3.0), 0.75, SKIN[i // 2 % 4], 5)
    for y in (-5.4, 5.4):
        for s in (-1, 1):
            b.bar(c + (0, y * 0.9, 0), (15.5 * s, 3 + y * 1.45, 0.4), 0.95, BLUE, 7, rough=0.4)
            b.box((15.5 * s, 3 + y * 1.45, 0.2), (4, 3.6, 1.4), STONE)
        b.bar((-7.2, 3 + y * 1.2, 18.0), (7.2, 3 + y * 1.2, 18.0), 0.45, BLUE, 5)
    b.bar(c - (0, 6.2, 0), c + (0, 6.2, 0), 1.7, RED, 12, rough=0.4)
    disc(b, c - (0, 6.25, 0), np.array((0, -1.0, 0)), 3.4, SUN, 16)
    disc(b, c - (0, 6.35, 0), np.array((0, -1.0, 0)), 2.2, RED, 16)
    b.box((0, 0, 0.4), (15, 9, 1.8), WOOD, pattern=3, rough=0.8)
    railing(b, [(-7.4, -4.4), (-2.4, -4.4)], 2.2, 2.6)
    railing(b, [(2.4, -4.4), (7.4, -4.4)], 2.2, 2.6)
    b.box((23, -6, 0.4), (8, 6, 7.4), WHITE, rough=0.5)                  # where the tickets are sold
    window(b, 23, -9.0, 3.8, 4.4, 3.0, RED, None, False)
    P.tent(b, 23, -6, 10.5, 0.0, RED, WHITE, 8.2, 6.0)
    folk(b, 7, (-14, 15, -12.5, -7), 0.4, 5.0, 0.3)
    for x in (-25, -18):
        flowers(b, x, -9, 2.6, (SUN, WHITE, RED), 0.4, 8)
    lamp(b, -27, 1, 14)


def helipad(b):
    lawn(b, 84, 38, 0.35, wild=0.06)
    a = np.linspace(0, 2 * PI, 37)
    ring = lambda r, z: np.stack([-6 + r * np.cos(a), -1 + r * 0.98 * np.sin(a), 0 * a + z], 1)
    skin(b, [ring(16.4, 0.3), ring(16.2, 1.0), ring(14.6, 1.02), ring(13.6, 1.03)], lambda i, j: np.array([STONE, (0.3, 0.3, 0.31), WHITE])[i], rough=0.8, shade=1.0)
    b.add(np.vstack([[(-6, -1, 1.03)], ring(13.6, 1.03)]), np.tile((0, 0, 1.0), (38, 1)), [(0, i, i + 1) for i in range(1, 37)], (0.22, 0.225, 0.235), rough=0.8, shade=1.0, pattern=3)
    for x, y, w, d in ((-10.4, -9.4, 1.8, 7.0), (-1.6, -9.4, 1.8, 7.0), (-6, -9.4, 7.4, 1.8)):
        b.quad([(x - w / 2, y - d / 2, 1.07), (x + w / 2, y - d / 2, 1.07), (x + w / 2, y + d / 2, 1.07), (x - w / 2, y + d / 2, 1.07)], SUN, shade=1.0)
    def heli(t):
        k = [(-6.6, 0.4, 5.2), (-5.0, 2.4, 4.9), (-2.0, 3.6, 5.0), (2.0, 3.6, 5.2), (5.0, 2.0, 6.4), (8.0, 0.9, 7.2), (19.0, 0.5, 8.2)]      # x, radius, middle
        q = np.linspace(0, 2 * PI, 15)
        skin(t, [[(x, r * math.cos(v), z + r * 0.95 * math.sin(v)) for v in q] for x, r, z in k], lambda i, j: np.where(((i < 2) & (j > 0) & (j < 7))[..., None], np.array(GLASS) * 1.5, np.where(((j < 7) | (i > 3))[..., None], np.array(RED), np.array(WHITE))), rough=0.2, coat=1.0)
        for s in (-1, 1):
            t.quad([(-1.6, s * 3.62, 4.8), (1.6, s * 3.62, 4.8), (1.6, s * 3.0, 7.2), (-1.6, s * 3.0, 7.2)], GLASS, rough=0.08, coat=1.0)
            t.bar((-6.0, s * 3.2, 0.3), (5.4, s * 3.2, 0.3), 0.28, STEEL, 6)
            t.bar((-6.0, s * 3.2, 0.3), (-7.2, s * 3.2, 1.0), 0.28, STEEL, 6)
            for x in (-2.6, 2.6):
                t.bar((x, s * 3.2, 0.4), (x, s * 2.0, 2.3), 0.24, STEEL, 5)
        t.box((0.4, 0, 8.2), (4.6, 2.4, 1.6), RED, taper=0.7, rough=0.3)
        t.bar((0.4, 0, 9.6), (0.4, 0, 11.4), 0.4, DARK, 7)
        for v in (0.35, 0.35 + PI / 2, 0.35 + PI, 0.35 + PI * 1.5):
            u, n = np.array((math.cos(v), math.sin(v), 0)), np.array((-math.sin(v), math.cos(v), 0))
            m = np.array((0.4, 0, 11.3))
            t.quad([m + u * 0.6 - n * 0.5, m + u * 15.5 - n * 0.6 - (0, 0, 0.7), m + u * 15.5 + n * 0.6 - (0, 0, 0.6), m + u * 0.6 + n * 0.5], (0.09, 0.09, 0.1), rough=0.5)
            t.quad([m + u * 13.8 - n * 0.6 - (0, 0, 0.55), m + u * 15.5 - n * 0.6 - (0, 0, 0.65), m + u * 15.5 + n * 0.6 - (0, 0, 0.55), m + u * 13.8 + n * 0.6 - (0, 0, 0.45)], SUN)
        t.quad([(17.0, 0, 8.4), (19.4, 0, 8.4), (21.0, 0, 13.0), (19.2, 0, 13.0)], WHITE, rough=0.3)
        for v in range(3):
            t.bar((19.4, -0.7, 9.6), (19.4 + 2.4 * math.cos(v * 2.1), -0.7, 9.6 + 2.4 * math.sin(v * 2.1)), 0.18, DARK, 4)
        t.box((16.6, 0, 8.2), (1.6, 6.0, 0.25), WHITE, bottom=True)
    put(b, (-6, 0.5, 1.05), rot(z=0.45), heli)
    b.box((28, 9, 0.3), (22, 10, 10), WHITE, rough=0.6)                  # a small house for the crew
    b.box((28, 8, 10.3), (24.5, 13, 0.9), BLUE, bottom=True, rough=0.4)
    glass(b, 19, 30, 3.9, 3.4, 8.8, 4, BLUE)
    door(b, 34.6, 4.0, 3.6, 7.6, BLUE)
    b.bar((38.4, 13, 0.3), (38.4, 13, 21.5), 0.3, WHITE, 5)              # a sack that shows the wind
    for k in range(4):
        r = 1.5 - 0.22 * k
        b.bar((38.2 - 1.9 * k, 13, 20.8 - 0.35 * k), (38.2 - 1.9 * (k + 1), 13, 20.8 - 0.35 * (k + 1)), r, (ORANGE, WHITE)[k % 2], 9, rough=0.7)
    h = guy(b, 13.5, -10.5, 0.4, ORANGE, NAVY, 2.4, "up", 5.4, WHITE)
    for q in h:
        b.bar(q, q + (0, 0, 1.8), 0.24, SUN, 5)
    guy(b, 24, -4.0, 0.4, WHITE, NAVY, PI, "hip", 5.3)
    b.box((20.5, -6.0, 0.4), (4.4, 2.6, 2.4), RED, 0.3, rough=0.4)
    for x, y, h in ((-37, 9, 21), (-30, 15, 18)):
        tree(b, x, y, h)
    for k in range(10):
        q = PI + (k + 0.5) * PI / 10
        b.ball((-6 + 17.4 * math.cos(q), -1 + 17.0 * math.sin(q), 0.8), 0.6, (0.95, 0.42, 0.02), 6, rough=0.15, coat=1.0)


def fire_house(b):
    """The house of the fire crew: three red gates, a high tower, a fire engine in front"""
    patch(b, 84, 38, (0.34, 0.34, 0.35), 0.25, corner=12, edge=(0.60, 0.60, 0.58), pattern=3)
    b.box((8, 8, 0.2), (56, 18, 25), CREAM, rough=0.85, pattern=4)
    b.box((8, 7.6, 25.2), (59, 21, 1.5), WHITE, bottom=True, rough=0.5)
    b.box((8, -1.3, 14.2), (56.6, 0.8, 1.3), RED, bottom=True, rough=0.5)
    for k, x in enumerate((-10.5, 8, 26.5)):
        b.box((x, -1.2, 0.2), (15.4, 0.6, 13.4), WHITE, rough=0.6)
        if k == 1:                                                       # an open gate with a light inside
            b.quad([(x - 6.8, -1.6, 0.3), (x + 6.8, -1.6, 0.3), (x + 6.8, -1.6, 12.6), (x - 6.8, -1.6, 12.6)], (0.06, 0.055, 0.05), rough=0.8)
            b.box((x, -1.7, 11.0), (9, 0.2, 0.5), (3.0, 2.4, 1.4), bottom=True, pattern=255)
            b.box((x, -1.9, 11.9), (13.6, 0.6, 1.2), RED, bottom=True)
        else:
            for i in range(5):
                b.box((x, -1.7, 0.4 + 2.45 * i), (13.6, 0.4, 2.3), RED, bottom=True, rough=0.4, coat=0.4)
            for u in (-4.4, 0, 4.4):
                b.quad([(x + u - 1.6, -1.95, 8.1), (x + u + 1.6, -1.95, 8.1), (x + u + 1.6, -1.95, 9.7), (x + u - 1.6, -1.95, 9.7)], GLASS, rough=0.08, coat=1.0)
        for u in (-4.2, 4.2):
            window(b, x + u, -1.0, 17.2, 4.4, 5.0, WHITE, None)
    b.box((-28, 7, 0.2), (15, 15, 52), RED, rough=0.8, pattern=4)        # the tower where the hoses dry
    for x in (-35.3, -20.7):
        b.box((x, -0.5, 0.2), (1.8, 1.0, 52), WHITE, rough=0.7)
    for z in (13, 24, 35):
        window(b, -28, -0.5, z, 3.6, 6.0, WHITE)
    door(b, -28, -0.5, 4.4, 8.0, BLUE)
    b.box((-28, 7, 46.6), (19, 19, 1.0), WHITE, bottom=True, rough=0.5)
    railing(b, [(-37.2, 16), (-37.2, -2.2), (-18.8, -2.2), (-18.8, 16)], 47.6, 3.0, WHITE, 3.0)
    b.box((-28, 7, 47.6), (11.4, 11.4, 6.2), (0.10, 0.18, 0.24), rough=0.08, coat=1.0)
    b.lathe((-28, 7, 52.6), [(11.6, 0), (0, 7.0)], (0.10, 0.13, 0.16), 4, smooth=False, turn=PI / 4, rough=0.6)
    b.ball((-28, 7, 59.8), 0.8, GOLD, 6, metal=1.0, rough=0.3)
    guy(b, -22.0, -0.6, 47.6, BLUE, NAVY, FRONT, "one", 5.2, WHITE)
    b.box((20, 5, 26.7), (5, 4, 2.2), STEEL, rough=0.6)                  # horns and boxes on the roof
    for e in (-1, 1):
        b.bar((-4 + e * 0.4, 1, 28.2), (-4 + e * 3.0, 1, 28.6), 0.5, SUN, 7)
    b.bar((-4, 1, 26.7), (-4, 1, 28.4), 0.3, DARK, 5)
    put(b, (13, -10.2, 0.25), rot(z=PI + 0.10), engine)
    h = guy(b, -9.0, -12.0, 0.25, SUN, DARK, 0.3, "fwd", 5.4, RED)
    way = [np.array(q, float) for q in ((*h[0][:2], h[0][2]), (-6.6, -12.6, 1.2), (-5.0, -13.6, 0.55), (-2.0, -14.2, 0.55), (0.4, -12.6, 0.55), (1.4, -10.4, 1.2), (2.6, -10.0, 3.2))]
    for p, q in zip(way, way[1:]):
        b.bar(p, q, 0.30, CREAM, 5, rough=0.8)
    guy(b, -14.6, -10.0, 0.25, SUN, DARK, -0.2, "hip", 5.4, RED)
    guy(b, 31.0, -12.0, 0.25, BLUE, NAVY, PI, "one", 5.3)
    b.cylinder((-19.0, -10.6, 0.2), 0.9, 2.6, RED, 9, rough=0.4)         # where the water comes from
    b.ball((-19.0, -10.6, 2.9), 0.95, SUN, 8)
    b.bar((-20.5, -10.6, 1.9), (-17.5, -10.6, 1.9), 0.42, SUN, 6)
    tree(b, 37, 12, 21, LEAF[1])
    flag(b, 33.0, 1, 26.5, 14, (TEAL, WHITE, TEAL), 0.2, 0.45)


def engine(t):
    """A fire engine that looks to +x, 25 cm long"""
    t.box((-3.5, 0, 1.6), (18, 7.4, 6.6), RED, bottom=True, rough=0.25, coat=0.8)
    t.box((9.3, 0, 1.6), (7.0, 7.4, 8.4), RED, bottom=True, rough=0.25, coat=0.8, taper=0.94)
    t.box((0, 0, 1.0), (25.6, 6.8, 0.8), DARK, bottom=True)
    t.box((13.0, 0, 1.4), (0.8, 7.6, 1.2), WHITE, bottom=True, rough=0.4)
    t.quad([(12.82, -3.0, 5.6), (12.82, 3.0, 5.6), (12.66, 3.0, 9.0), (12.66, -3.0, 9.0)], GLASS, rough=0.08, coat=1.0)
    for s in (-1, 1):
        t.box((-3.5, s * 3.72, 3.3), (18.1, 0.12, 0.9), WHITE, bottom=True)
        t.box((9.2, s * 3.66, 3.3), (7.0, 0.16, 0.9), WHITE, bottom=True)
        q = [(7.0, s * 3.66, 5.8), (11.8, s * 3.66, 5.8), (11.6, s * 3.56, 9.0), (7.0, s * 3.56, 9.0)]
        t.quad(q if s < 0 else q[::-1], GLASS, rough=0.08, coat=1.0)
        for x in (-9.6, -4.6, 0.4):
            t.box((x, s * 3.74, 4.6), (4.2, 0.14, 3.0), STEEL, bottom=True, metal=0.7, rough=0.35)
        for x in (-8.0, 8.4):
            wheel(t, (x, s * 3.3, 1.75), (0, s, 0), 1.75, 1.3, WHITE, 12)
        t.ball((13.05, s * 2.7, 3.6), 0.6, (0.9, 0.85, 0.7), 6, rough=0.1, coat=1.0)
        t.box((9.2, s * 1.9, 10.0), (1.4, 1.8, 0.9), (0.04, 0.16, 0.75), bottom=True, rough=0.1, coat=1.0)
        a, c = np.array((-12.2, s * 1.2, 9.2)), np.array((8.0, s * 1.2, 11.6))
        t.bar(a, c, 0.26, STEEL, 5, metal=0.8, rough=0.3)                # the ladder
    for k in range(11):
        x = -11.6 + 1.9 * k
        t.bar((x, -1.2, 9.25 + 0.119 * (x + 12.2)), (x, 1.2, 9.25 + 0.119 * (x + 12.2)), 0.15, STEEL, 3)
    t.box((-9.0, 0, 8.2), (2.4, 2.4, 1.3), DARK)
    t.box((6.6, 0, 10.0), (0.8, 3.2, 1.2), DARK)


def coaster(b):
    """A roller coaster: up at the back, down through a loop, back along the front"""
    lawn(b, 98, 38, 0.4, wild=0.06)
    up = (0, 0, 1.0)
    m = np.array((25.0, 0, 20.0))                                        # middle of the loop
    key = [((20, -11, 5.5), up), ((0, -11.5, 5.5), up), ((-22, -11, 5.5), up), ((-38, -8, 6.5), (0.25, 0.25, 0.9)), ((-43.5, 1, 9), (0.45, 0, 0.9)), ((-39, 9, 15), (0.2, -0.1, 0.95)), ((-29, 11, 28), up), ((-20, 11, 41), up), ((-10, 11, 50), up), ((-1, 10.5, 49), up), ((6, 9.5, 36), up), ((12, 8, 19), up)]
    for k in range(9):                                                   # once around, a little nearer to the front all the time
        q = -PI / 2 + 2 * PI * k / 8
        p = np.array((m[0] + 12.5 * math.cos(q), 6.5 - 1.05 * k, m[2] + 13.0 * math.sin(q)))
        key.append((tuple(p), (-math.cos(q), 0, -math.sin(q))))
    key += [((38, -3.5, 7.5), (-0.1, -0.2, 0.95)), ((43.5, -8, 7.0), (-0.45, 0, 0.9)), ((35, -11.8, 6.0), (-0.1, 0.35, 0.9))]
    K, U, N = np.array([k[0] for k in key], float), np.array([k[1] for k in key], float), len(key)
    def on(M, u):                                                        # a smooth closed way through all places
        i, f = int(u) % N, u - int(u)
        a, c, d, e = M[i - 1], M[i], M[(i + 1) % N], M[(i + 2) % N]
        return 0.5 * (2 * c + (d - a) * f + (2 * a - 5 * c + 4 * d - e) * f * f + (3 * c - a - 3 * d + e) * f ** 3)
    n = N * 4
    P3, V = np.array([on(K, k / 4) for k in range(n)]), np.array([on(U, k / 4) for k in range(n)])
    D = np.roll(P3, -1, 0) - np.roll(P3, 1, 0)
    D /= np.linalg.norm(D, axis=1)[:, None]
    S = np.cross(D, V)
    S /= np.linalg.norm(S, axis=1)[:, None]
    W = np.cross(S, D)
    for k in range(n):
        j = (k + 1) % n
        for e in (-1, 1):
            b.bar(P3[k] + S[k] * 1.25 * e, P3[j] + S[j] * 1.25 * e, 0.33, ORANGE, 3, rough=0.35, coat=0.5)
        b.bar(P3[k] - W[k] * 1.2, P3[j] - W[j] * 1.2, 0.52, BLUE, 3, rough=0.4)
        for e in (-1, 1):
            p, q = P3[k] + S[k] * 1.25 * e, P3[k] - W[k] * 1.2
            b.quad([p - D[k] * 0.2, p + D[k] * 0.2, q + D[k] * 0.2, q - D[k] * 0.2], WHITE)
    for k in list(range(4, 48, 4)) + [82, 86, 90, 94]:                   # its legs
        p = P3[k % n] - W[k % n] * 1.4
        if p[2] < 9:
            b.bar((p[0], p[1], 0.3), p, 0.45, WHITE, 5, rough=0.4)
            continue
        w = 1.2 + p[2] * 0.055
        for e in (-1, 1):
            b.bar((p[0], p[1] + e * w, 0.3), p, 0.42, WHITE, 5, rough=0.4)
        for z in np.arange(10, p[2] - 5, 11):
            f = w * (1 - z / p[2])
            b.bar((p[0], p[1] - f, z), (p[0], p[1] + f, z), 0.25, WHITE, 3)
    top = [P3[k] - W[k] * 1.4 for k in range(24, 45, 4)]                 # crosses between the high legs
    for p, q in zip(top, top[1:]):
        for z in np.arange(9, min(p[2], q[2]) - 3, 11):
            b.bar((p[0], p[1], z), (q[0], q[1], min(z + 11, q[2])), 0.22, WHITE, 3)
    for e in (-1, 1):                                                    # what holds the loop
        x = m[0] + e * 15.6
        b.bar((x + e * 3, 11, 0.3), (m[0] + e * 13.8, 2.3 + (1 if e < 0 else -1) * -2.0, 20), 0.7, BLUE, 6, rough=0.4)
    b.bar((m[0], 13.5, 0.3), (m[0], 13.5, 36.5), 0.8, BLUE, 7, rough=0.4)
    b.bar((m[0], 13.5, 36.0), (m[0], 2.4, 34.6), 0.6, BLUE, 6, rough=0.4)
    for i, c in enumerate((RED, SUN, RED, SUN)):                         # the train, just over the top
        u = 9.35 - 0.36 * i
        p, d, v = on(K, u), on(K, u + 0.05) - on(K, u - 0.05), on(U, u)
        d /= np.linalg.norm(d)
        s = np.cross(v, d)
        s /= np.linalg.norm(s)
        def wagon(t):
            t.box((0, 0, 0.4), (4.4, 3.4, 1.0), c, bottom=True, rough=0.25, coat=0.8)
            t.box((1.7, 0, 1.4), (0.9, 3.2, 0.9), c, bottom=True, rough=0.25, coat=0.8, taper=0.8)
            t.box((-1.9, 0, 1.4), (0.5, 3.2, 1.5), DARK)
            for y in (-0.8, 0.8):
                t.lathe((-0.6, y, 1.2), [(0.6, 0), (0.6, 1.2), (0.2, 1.6)], (BLUE, WHITE)[int(y > 0)], 6)
                t.ball((-0.5, y, 3.2), 0.52, SKIN[(i + int(y > 0)) % 4], 6)
                for e in (-0.35, 0.35):
                    t.bar((-0.6, y + e, 2.4), (-0.2, y + e * 1.4, 4.5), 0.16, SKIN[i % 4], 3)
        put(b, p, np.stack([d, s, np.cross(d, s)], 1), wagon)
    b.box((-9, -11.3, 0.3), (27, 8.4, 2.4), PAVE, rough=0.8, pattern=3)  # the station
    for x in (-21, -9, 3):
        for y in (-14.8, -7.6):
            b.bar((x, y, 2.6), (x, y, 13.0), 0.38, WHITE, 5)
    X = np.linspace(-24, 6, 13)
    skin(b, [np.stack([X, 0 * X + y, 0 * X + z], 1) for y, z in ((-16.4, 12.4), (-11.2, 15.6), (-6.0, 12.4))], lambda i, j: np.where((j % 2 == 0)[..., None], np.array(RED), np.array(WHITE)), rough=0.6, shade=0.97)
    b.box((-9, -16.4, 11.3), (30, 0.4, 1.3), SUN, bottom=True, rough=0.5)
    squares(b, -9, -16.65, 11.5, 18, 0.9, 16, 1)
    for x, c, p in ((-17, TEAL, "up"), (-4.4, ORANGE, "one")):
        guy(b, x, -14.0, 2.7, c, JEANS, FRONT, p, 4.8)
    tree(b, 44, 12, 17, LEAF[1])


def workshop(b):
    patch(b, 92, 38, (0.30, 0.29, 0.28), 0.3, corner=10, edge=(0.5, 0.49, 0.46), pattern=3)
    br = BRICK
    b.box((-4, 7, 0.2), (72, 20, 19), br, rough=0.95, pattern=3)
    for k in range(4):                                                   # a roof like a saw
        x0, x1 = -40 + 18 * k, -22 + 18 * k
        q = [(x0, 19.2), (x0, 28.5), (x1, 19.2)]
        for y, n in ((-3.0, -1), (17, 1)):
            b.add([(x, y, z) for x, z in q], np.tile((0, n, 0.0), (3, 1)), [(0, 1, 2)], np.array(br) * 1.15, rough=0.95, pattern=3)
        b.quad([(x0, -3.6, 28.7), (x0, 17.4, 28.7), (x1 + 0.2, 17.4, 19.4), (x1 + 0.2, -3.6, 19.4)], (0.20, 0.23, 0.25), rough=0.6, shade=1.0)
        b.quad([(x0 - 0.05, -3.0, 20.0), (x0 - 0.05, 17, 20.0), (x0 - 0.05, 17, 27.8), (x0 - 0.05, -3.0, 27.8)], (0.10, 0.18, 0.24), rough=0.08, coat=1.0)
        b.bar((x0, -3.3, 28.6), (x1, -3.3, 19.3), 0.4, CREAM, 4)
        b.bar((x0, -3.3, 19.3), (x0, -3.3, 28.6), 0.4, CREAM, 4)
        disc(b, np.array((x0 + 5.0, -3.1, 23.0)), np.array((0, -1.0, 0)), 2.0, CREAM, 14)
        disc(b, np.array((x0 + 5.0, -3.2, 23.0)), np.array((0, -1.0, 0)), 1.6, (0.06, 0.10, 0.13), 14, rough=0.08, coat=1.0)
    b.box((-4, -3.2, 17.8), (73, 0.8, 1.2), CREAM, bottom=True, rough=0.8)
    for x in np.arange(-40, 33, 18):
        b.box((x, -3.4, 0.2), (1.8, 1.2, 17.8), np.array(br) * 0.85, rough=0.95, pattern=3)
    for k, x in enumerate((-31, 23)):                                    # wide windows with many panes
        window(b, x, -3.05, 5, 11, 9.5, CREAM, None, False)
        for u in np.linspace(-5.5, 5.5, 6):
            b.quad([(x + u - 0.13, -3.27, 5), (x + u + 0.13, -3.27, 5), (x + u + 0.13, -3.27, 14.5), (x + u - 0.13, -3.27, 14.5)], CREAM)
        for z in (8.1, 11.3):
            b.quad([(x - 5.5, -3.27, z), (x + 5.5, -3.27, z), (x + 5.5, -3.27, z + 0.26), (x - 5.5, -3.27, z + 0.26)], CREAM)
    for x, c, k in ((-13, TEAL, 0), (5, TEAL, 1)):                      # two gates, one is open
        b.box((x, -3.2, 0.2), (13.6, 0.6, 14.6), CREAM, rough=0.8)
        b.quad([(x - 6, -3.55, 0.3), (x + 6, -3.55, 0.3), (x + 6, -3.55, 13.8), (x - 6, -3.55, 13.8)], (0.07, 0.055, 0.045) if k else c, rough=0.7)
        if k == 0:
            for u in range(-2, 3):
                b.box((x + 2.2 * u, -3.6, 0.6), (0.3, 0.3, 13), np.array(c) * 0.7)
        else:
            b.box((x, -3.65, 12.2), (9, 0.2, 0.5), (3.0, 2.2, 1.1), bottom=True, pattern=255)
            for s in (-1, 1):
                put(b, (x + 6.2 * s, -3.6, 0.3), rot(z=s * -1.0 + (0 if s > 0 else PI)), lambda t: t.box((3.0, 0, 0), (6, 0.5, 13.4), c, rough=0.6))
    P.racer(b, (5, -8.6, 0.3), FRONT - 0.2, WHITE, RED, 1.75)
    b.lathe((36.5, 10, 0.2), [(4.6, 0), (4.4, 6), (2.9, 52), (3.4, 53), (3.4, 55), (2.4, 55.2)], np.array(br) * 1.1, 14, rough=0.95, pattern=3)      # a high chimney
    for z in (38, 44):
        b.lathe((36.5, 10, z), [(3.45, 0), (3.28, 3)], WHITE, 14, rough=0.8)
    for x, y, h, k in ((39.0, -5.5, 4.0, ORANGE), (36.0, -6.5, 4.0, BLUE), (37.6, -5.8, 4.0, SUN)):
        b.cylinder((x, y, 0.3 if k is not SUN else 4.3), 1.45, h, k, 10, rough=0.4, coat=0.4)
    for k in range(3):
        b.box((-41, -7 - 0.2 * k, 0.3 + 2.4 * k), (6 - k, 4, 2.3), np.array(WOOD) * (1.0 + 0.15 * k), 0.1 * k, pattern=3)
    guy(b, -3.6, -10.5, 0.3, BLUE, BLUE, 0.4, "hip", 5.4, SUN)
    guy(b, 13.4, -9.0, 0.3, ORANGE, NAVY, PI - 0.2, "fwd", 5.4)
    put(b, (-24, -11.2, 0.3), rot(z=PI + 0.06), lambda t: van(t, SUN, WHITE), 0.95)


def windmill(b):
    lawn(b, 62, 38, 0.45, wild=0.10)
    x, y = 9, 5
    b.lathe((x, y, 0.3), [(12.0, 0), (11.6, 9.6)], BRICK, 8, smooth=False, turn=PI / 8, rough=0.95, pattern=3)
    b.lathe((x, y, 9.8), [(14.4, 0), (14.4, 0.7), (0, 0.72)], WOOD, 16, rough=0.8)
    a = [(x + 14.0 * math.cos(q), y + 14.0 * math.sin(q)) for q in np.linspace(-PI, 0, 9)]
    railing(b, a, 10.5, 2.8, WHITE, 6)
    for q in np.linspace(-PI, 0, 9):
        b.bar((x + 13.6 * math.cos(q), y + 13.6 * math.sin(q), 9.8), (x + 11.6 * math.cos(q), y + 11.6 * math.sin(q), 5.2), 0.3, WOOD, 4)
    b.lathe((x, y, 10.4), [(10.6, 0), (6.6, 24)], (0.80, 0.77, 0.70), 8, smooth=False, turn=PI / 8, rough=0.85, pattern=4)
    for z, r in ((10.5, 10.65), (34.0, 6.9)):
        b.lathe((x, y, z), [(r, 0), (r, 1.0)], RED, 8, smooth=False, turn=PI / 8)
    b.lathe((x, y, 35.0), [(7.4, 0), (7.0, 2.4), (4.6, 5.8), (0, 7.4)], (0.16, 0.085, 0.05), 12, rough=0.8, pattern=3)
    window(b, x, y - 9.05, 14.8, 2.8, 4.2, RED)
    window(b, x, y - 7.35, 24.6, 2.4, 3.6, RED)
    door(b, x, y - 11.0, 4.0, 7.4, TEAL)
    c = np.array((x, y - 9.4, 38.0))                                     # the four sails
    b.bar((x, y - 4, 38.4), c - (0, 0.8, 0), 0.9, DARK, 8)
    disc(b, c - (0, 0.85, 0), np.array((0, -1.0, 0)), 0.9, SUN, 8)
    for k in range(4):
        v = 0.42 + k * PI / 2
        u, n = np.array((math.cos(v), 0, math.sin(v))), np.array((-math.sin(v), 0, math.cos(v)))
        b.bar(c, c + u * 22.4, 0.34, WOOD, 5)
        for i in range(5):
            p, q = c + u * (4.6 + 3.5 * i) - (0, 0.2, 0), c + u * (4.6 + 3.5 * (i + 1)) - (0, 0.2, 0)
            b.quad([p + n * 0.3, q + n * 0.3, q + n * 4.0 - (0, 0.6, 0), p + n * 4.0 - (0, 0.6, 0)], (WHITE, RED)[1 if i == 4 else 0], rough=0.8, shade=0.97)
            b.bar(p + (0, 0, 0) - n * 0.0, p + n * 4.1 - (0, 0.7, 0), 0.13, WOOD, 3)
        b.bar(c + u * 4.6 + n * 4.1 - (0, 0.8, 0), c + u * 22.1 + n * 4.1 - (0, 0.8, 0), 0.16, WOOD, 3)
    house(b, -18.5, 1.5, 18, 13, 10.5, 9, CREAM, (0.44, 0.115, 0.050), True, 3, 1, (0.04, 0.17, 0.42), WHITE, False, 1, (0.04, 0.17, 0.42), 0.3)
    for k in range(4):                                                   # beds of flowers in rows
        for i in range(7):
            b.ball((-25.5 + 4.2 * i + k * 0.6, -15.2 + 2.4 * k, 0.9), 1.25, (RED, SUN, WHITE, ORANGE)[k], 5, squash=0.7, bumps=0.15, rough=0.8)
    fence(b, 4, 28, -13.6, 4.4, WHITE, 1.8)
    guy(b, 1.4, -9.0, 0.4, SUN, JEANS, 2.6, "hip", 5.3, CREAM)
    for x_, y_, h in ((26.5, -4, 17), (-27.4, 13.0, 19)):
        tree(b, x_, y_, h, LEAF[1])


def carousel(b):
    patch(b, 58, 38, (0.48, 0.43, 0.36), 0.35, corner=4, edge=(0.62, 0.60, 0.56), pattern=3)
    b.lathe((0, 0, 0.3), [(17.0, 0), (17.0, 1.5), (16.8, 1.7), (0, 1.7)], (0.52, 0.32, 0.15), 30, rough=0.5, pattern=3)
    a = np.linspace(0, 2 * PI, 25)
    ring = lambda r, z, w=0.0: np.stack([r * np.cos(a), r * np.sin(a), 0 * a + z + w * np.abs(np.sin(a * 6))], 1)
    two = lambda A, B: lambda i, j: np.where((j % 2 == 0)[..., None], np.array(A), np.array(B))
    skin(b, [ring(17.05, 0.5), ring(17.05, 1.6)][::-1], two(RED, SUN), rough=0.4)
    skin(b, [ring(17.6, 18.0), ring(13.0, 21.4), ring(7.0, 25.6), ring(3.4, 30.0), ring(0.5, 34.6)][::-1], two(TEAL, WHITE), rough=0.6, coat=0.2, shade=0.97)
    skin(b, [ring(17.6, 15.4, 1.1), ring(17.7, 18.1)][::-1], two(SUN, RED), rough=0.5, shade=0.95)
    skin(b, [ring(17.4, 17.6), ring(4.0, 18.0)], CREAM, rough=0.7, shade=0.8)
    b.cylinder((0, 0, 2.0), 4.4, 16, CREAM, 12, rough=0.5)
    for k in range(6):
        q = k * PI / 3
        b.box((4.3 * math.cos(q), 4.3 * math.sin(q), 4.4), (0.5, 3.0, 10.4), (0.22, 0.34, 0.42), q, rough=0.05, coat=1.0, bottom=True)
    for k in range(9):
        q = k * 2 * PI / 9 - 0.45
        p = np.array((13.0 * math.cos(q), 13.0 * math.sin(q)))
        up = 1.2 + 1.3 * (k % 2)
        b.bar((*p, 2.0), (*p, 17.8), 0.24, GOLD, 5, metal=1.0, rough=0.25)
        kart(b, p[0], p[1], q + PI / 2, (RED, BLUE, SUN, ORANGE, TEAL, WHITE)[k % 6], (WHITE, SUN, RED)[k % 3], math.sin(q) < 0.2 and k % 2 == 0, z=1.9 + up, size=1.05)
    for k in range(12):
        q = k * PI / 6 + 0.13
        b.ball((17.9 * math.cos(q), 17.9 * math.sin(q), 18.2), 0.5, (2.2, 1.7, 0.9), 5, pattern=255)
    flag(b, 0, 0, 34, 7.6, (ORANGE, ORANGE, DARK), 0.2, 0.5)
    b.box((23.4, -7, 0.3), (5.4, 5, 7.4), BLUE, rough=0.5)
    window(b, 23.4, -9.5, 3.6, 3.0, 2.8, WHITE, None, False)
    b.lathe((23.4, -7, 7.7), [(4.4, 0), (2.4, 1.6), (0, 5.0)], SUN, 4, smooth=False, turn=PI / 4, rough=0.6)
    guy(b, -21, -9.4, 0.35, RED, JEANS, 0.5, "hip", 5.3)
    guy(b, -18.4, -12.0, 0.35, SUN, KHAKI, 0.9, "up", 3.6)
    guy(b, 18.8, -12.2, 0.35, TEAL, NAVY, 1.6, "fwd", 5.2, WHITE)


def hotel(b):
    patch(b, 74, 38, (0.46, 0.43, 0.38), 0.4, corner=9, edge=(0.62, 0.60, 0.56), pattern=3)
    warm = (0.74, 0.50, 0.30)
    b.box((-9, 7, 0.3), (38, 20, 55), warm, rough=0.8, pattern=4)
    b.box((20, 8, 0.3), (24, 18, 37), WHITE, rough=0.7, pattern=4)
    for k in range(6):                                                   # floors with balconies
        z = 11.5 + 7.2 * k
        glass(b, -27, -4, -3.10, z + 0.5, z + 5.8, 6, CREAM, False)
        b.box((-15.5, -4.6, z - 0.4), (24.4, 3.6, 0.7), WHITE, bottom=True, rough=0.5)
        b.quad([(-27.6, -6.35, z + 0.3), (-3.4, -6.35, z + 0.3), (-3.4, -6.35, z + 2.4), (-27.6, -6.35, z + 2.4)], (0.16, 0.30, 0.36), rough=0.08, coat=1.0)
        b.bar((-27.6, -6.35, z + 2.6), (-3.4, -6.35, z + 2.6), 0.18, WHITE, 4)
        for x in (-19.5, -11.5):
            b.box((x, -4.5, z + 0.3), (0.4, 3.0, 5.4), warm)
        for x in (1.0, 6.2):
            window(b, x, -3.0, z + 0.8, 2.8, 4.4, WHITE, None, False, False)
        if k < 4:
            glass(b, 11, 29.4, -1.1, z - 0.6, z + 3.8, 7, WHITE, False)
            b.box((20.2, -1.3, z + 4.4), (20, 0.7, 1.0), TEAL, bottom=True, rough=0.5)
    for k, (x, z) in enumerate(((-23, 11.5), (-8, 18.7), (-15.6, 33.1), (-24, 40.3))):
        P.person(b, x, -5.0, z + 0.3, P.TEAMS[k][0], FRONT, k % 2 == 0, 4.8)
    for x, z, c in ((-15.0, 26.2, TEAL), (-6.4, 40.6, SUN)):              # flags of fans on the balconies
        b.quad([(x - 2.6, -6.5, z - 2.6), (x + 2.6, -6.5, z - 2.6), (x + 2.6, -6.5, z + 2.0), (x - 2.6, -6.5, z + 2.0)], c, rough=0.9)
        b.quad([(x - 2.6, -6.55, z - 1.1), (x + 2.6, -6.55, z - 1.1), (x + 2.6, -6.55, z + 0.5), (x - 2.6, -6.55, z + 0.5)], WHITE, rough=0.9)
    b.box((-9, 6, 55.3), (41, 23, 1.4), WHITE, bottom=True, rough=0.5)
    b.box((-2, 9, 56.7), (12, 9, 4.6), CREAM, rough=0.7)
    b.box((20, 7.4, 37.3), (26, 20.6, 1.2), WHITE, bottom=True, rough=0.5)
    railing(b, [(7.6, -2.4), (32.4, -2.4)], 38.5, 2.6)
    parasol(b, 15, 3, 38.5, 10, 5.0, RED, WHITE, 10)
    for x in (22, 27, 31):
        b.ball((x, 2, 40.0), 1.9, LEAF[0], 7, bumps=0.15, pattern=21)
    glass(b, -26, 8, -3.12, 1.4, 8.6, 9, DARK)                           # the entrance
    b.quad([(-13.0, -3.35, 0.5), (-5.0, -3.35, 0.5), (-5.0, -3.35, 8.4), (-13.0, -3.35, 8.4)], (0.80, 0.55, 0.26), rough=0.15, coat=1.0)
    b.box((-9, -7.4, 8.8), (20, 9, 0.9), DARK, bottom=True, rough=0.4)
    for x in (-18, 0):
        b.bar((x, -11.2, 0.4), (x, -11.2, 8.9), 0.4, GOLD, 8, metal=1.0, rough=0.3)
    b.quad([(-12.4, -14.6, 0.45), (-5.6, -14.6, 0.45), (-5.6, -3.4, 0.45), (-12.4, -3.4, 0.45)], RED, rough=0.9, shade=0.9)
    awning(b, 11, 29.4, -1.2, 8.2, 4.2, 1.4, TEAL, WHITE, 10)
    glass(b, 11, 29.4, -1.1, 1.4, 7.4, 6, DARK)
    car(b, 13, -12.0, 0.4, PI, (0.40, 0.03, 0.025), 1.8)
    for x in (-23.4, 5.2, 31.4):
        b.box((x, -8.2, 0.4), (3.4, 3.4, 2.4), WHITE, rough=0.6)
        b.cone((x, -8.2, 2.6), 1.7, 8.5, (0.05, 0.16, 0.04), 9, pattern=21, rough=0.9)
    guy(b, -3.4, -9.0, 0.4, RED, NAVY, FRONT, "one", 5.4, RED)


def tower_glass(b):
    patch(b, 60, 38, (0.38, 0.38, 0.39), 0.4, corner=5, edge=(0.62, 0.61, 0.58), pattern=3)
    a = np.linspace(0, 2 * PI, 19)
    def body(x, y, rx, ry, z0, z1, floors, c, d, twist=0.0):
        for k in range(floors):
            u = [z0 + (z1 - z0) * (k + q) / floors for q in (0, 0.74, 1.0)]
            s = 1 - 0.16 * (k / floors) ** 2
            net = lambda z, o: np.stack([x + rx * s * o * np.cos(a + twist), y + ry * s * o * np.sin(a + twist), 0 * a + z], 1)
            skin(b, [net(u[0], 0.985), net(u[1], 0.985)][::-1], lambda i, j, k=k: np.where(((j * 5 + k * 3) % 7 < 2)[..., None], np.array(c) * 1.7, np.array(c)), rough=0.07, coat=1.0, shade=0.95)
            skin(b, [net(u[1], 1.03), net(u[2], 1.03), net(u[2], 0.985)][::-1], d, rough=0.5, shade=0.95)
        disc(b, np.array((x, y, z1)), np.array((0, 0, 1.0)), min(rx, ry) * 0.86, STEEL, 16)
        return s
    body(-9, 6, 13.5, 11.0, 7.0, 55.0, 10, (0.060, 0.125, 0.175), WHITE)
    body(15, 7, 10.0, 9.0, 7.0, 36.0, 7, (0.12, 0.085, 0.045), ORANGE)
    b.lathe((-9, 6, 55), [(9.8, 0), (9.0, 2.0), (0, 2.4)], WHITE, 20, rough=0.4)
    b.bar((-9, 6, 57), (-9, 6, 61.6), 0.35, STEEL, 5)
    b.box((2, 4, 0.3), (46, 20, 7.4), (0.70, 0.69, 0.67), rough=0.5)
    b.box((2, 3.4, 7.2), (49, 23, 1.0), WHITE, bottom=True, rough=0.4)
    glass(b, -20, 24, -6.1, 1.2, 6.8, 11, DARK)
    for k in range(5):
        bush(b, 26 - 3.0 * k if k < 2 else 4.5 - 2.4 * k, -5.0, 1.7, LEAF[k % 2], 8.2)
    folk(b, 3, (-2, 24, -6.5, -3), 8.2, 4.8, 0.3, FRONT)
    b.lathe((0, -12.0, 0.4), [(5.2, 0), (5.2, 1.4), (4.6, 1.4), (4.6, 0.9), (0, 0.95)], STONE, 18, rough=0.7)      # a fountain with a ball
    disc(b, np.array((0, -12.0, 1.5)), np.array((0, 0, 1.0)), 4.6, (0.05, 0.25, 0.30), 18, rough=0.06, coat=1.0)
    b.cylinder((0, -12.0, 1.0), 1.1, 2.0, STONE, 9)
    b.ball((0, -12.0, 5.0), 2.3, GOLD, 10, metal=1.0, rough=0.18)
    for x in (-22, -14, 14, 22):
        b.box((x, -11.0, 0.4), (4.2, 4.2, 1.2), (0.58, 0.56, 0.52))
        b.cylinder((x, -11.0, 1.4), 0.4, 6.0, WOOD, 6)
        for k in range(2):
            b.ball((x + 0.5 * k, -11.0, 8.2 + 3.0 * k), 3.3 - 0.8 * k, np.array(LEAF[int(x > 0)]) * (1 + 0.2 * k), 10, bumps=0.18, pattern=21, rough=0.9)
    for x, y, c, t in ((-8, -13, BLUE, 0.4), (7.6, -13.6, RED, 2.6)):
        guy(b, x, y, 0.4, c, NAVY, t, "down", 5.3)


EDGE = [tyre_pile, jerry_can, trolley, helmet, trophy, flag_stand, megaphone, wrench, barrier, extinguisher, wheel_gun, stopwatch, pit_board, cool_box, bubbly]
MIDDLE = [tyre_change, food_truck, podium, marshal, show_car, shady_tree, fuel, tv_crane, fans, scoreboard, cafe, tow_truck, giant_cup, kart_grid, souvenirs, tyre_corner, ice_cart, band, playground]
BACK = [garages, village, camping, big_wheel, hospitality, park, control, stand_open, town_hall, kart_yard, hotel, trucks, workshop, helipad, windmill, stand_sails, carousel, tower_glass, coaster, fire_house]


def fit(b, wide, deep, high):
    """Makes a piece a little smaller when it is larger than its row allows"""
    p = np.concatenate([v["pos"][:, :3] for v in b.v]) / 32767 * b.extent
    size = np.ptp(p, axis=0)
    s = min(1.0, wide / size[0], deep / size[1], high / p[:, 2].max())
    if s < 1:
        for v in b.v:
            v["pos"][:, :3] = np.round(v["pos"][:, :3] * s)


LOW = (park, camping, kart_yard, helipad)                                # one looks over these at the far view


def pieces(night=False):
    out = []
    for ring, all_ in enumerate((EDGE, MIDDLE, BACK)):
        for k, f in enumerate(all_):
            b = Builder(120, SKY, GROUND, 100 * ring + k + 7)
            f(b)
            if ring and f not in (stand_open, stand_sails):                # (the pattern of the people counts with real heights)
                fit(b, *((45, 26, 24) if ring == 1 else (100, 40, 23.6 if f in LOW else 62)))
            out.append(dict(name=f.__name__, ring=ring, b=b, lamps=[]))
    return out
