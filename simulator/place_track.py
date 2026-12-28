"""A race track on a sunny day: a full grandstand, the pits with their garages, a start gantry, a hill with the road on it, balloons in the sky.

South (-y) the main grandstand with a lane full of racing cars, north the pits and the tower, east (+x) the start gantry and the hill,
west an arch over the road and the paddock (trucks, tents), in the corners a second stand, the big screen, trees and a wheel"""
import math

import numpy as np

from build3d import Builder

RED, BLUE, SUN, WHITE, TEAL, ORANGE = (0.66, 0.030, 0.022), (0.022, 0.125, 0.52), (0.86, 0.52, 0.02), (0.78, 0.77, 0.74), (0.02, 0.34, 0.33), (0.82, 0.24, 0.02)
STEEL, DARK, TAR = (0.42, 0.44, 0.47), (0.030, 0.032, 0.038), (0.066, 0.070, 0.078)
TEAMS = [(RED, WHITE), (BLUE, SUN), (SUN, DARK), (TEAL, WHITE), (ORANGE, BLUE), (WHITE, RED), (DARK, SUN), (BLUE, WHITE)]
RISE, DEEP, FOOT = 4.2, 6.0, 8.0                                      # a row of the stands; the light program (pattern 36) counts with RISE and FOOT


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


def sheet(b, a, c, z0, z1, id, **k):
    """A standing board from a to c (x, y), seen from the side that lies left of a -> c; pattern 37 paints it (its place on the board goes in as colour)"""
    b.quad([(*a, z0), (*c, z0), (*c, z1), (*a, z1)], [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], pattern=37, id=id, **{"rough": 0.45, **k})


def frame(x, y, turn):
    """at(u, d, z): u along the front, d behind it, for something at x, y whose front looks to turn"""
    c, s = math.cos(turn), math.sin(turn)
    return lambda u, d, z: (x - c * d - s * u, y - s * d + c * u, z)


def person(b, x, y, z, shirt, turn=0.0, up=False, h=3.0):
    r, k = b.rng, h / 3.0
    b.lathe((x, y, z), [(0.42 * k, 0), (0.50 * k, 1.35 * k)], np.array(((0.03, 0.04, 0.08), (0.10, 0.09, 0.08), shirt)[r.integers(3)]), 6, turn=turn, squash=1.4)
    b.lathe((x, y, z), [(0.52 * k, 1.3 * k), (0.62 * k, 2.1 * k), (0.2 * k, 2.4 * k)], shirt, 6, turn=turn, squash=1.4)
    b.ball((x, y, z + 2.68 * k), 0.36 * k, ((0.50, 0.29, 0.19), (0.24, 0.13, 0.08), (0.60, 0.38, 0.26))[r.integers(3)], 6)
    c, s = math.cos(turn), math.sin(turn)
    for q in (-1, 1):
        a = np.array((x - s * q * 0.8 * k, y + c * q * 0.8 * k, z + 2.0 * k))
        b.bar(a, a + ((-s * q * 0.5 * k, c * q * 0.5 * k, 1.1 * k) if up else (c * 0.3 * k, s * 0.3 * k, -0.85 * k)), 0.17 * k, shirt, 4)


def racer(b, at, turn, color, second, big=1.0):
    """An open racing car, about 10 cm long, driven by somebody with a helmet"""
    def box(x, y, z, l, w, h, c, taper=1.0, **k):
        p = b.turned(np.array([(x * big, y * big, z * big)]), at, turn)[0]
        b.box(p, (l * big, w * big, h * big), c, turn, bottom=True, taper=taper, **{"rough": 0.28, "coat": 0.8, **k})
    side = [(-4.2, 0.5, 1.1, 0.5), (-1.2, 0.5, 2.15, 0.75), (0.4, 0.5, 1.75, 0.85), (2.2, 0.5, 1.35, 0.55), (4.7, 0.5, 0.8, 0.3)]                # x, lower, upper edge, half width
    q = np.array([[(x, -w, lo), (x, w, lo), (x, w * 0.75, hi), (x, -w * 0.75, hi), (x, -w, lo)] for x, lo, hi, w in side]) * big
    skin(b, b.turned(q.reshape(-1, 3), at, turn).reshape(q.shape), color, rough=0.28, coat=0.8)
    for y in (-1, 1):
        box(-0.9, y * 1.15, 0.45, 3.4, 0.95, 0.95, second, 0.86)
        box(-4.4, y * 1.35, 1.2, 1.2, 0.12, 1.3, second)
        for x, r, w in ((-3.1, 0.98, 0.95), (3.0, 0.90, 0.75)):
            c = b.turned(np.array([(x, y * 1.35, r), (x, y * (1.35 + w), r)]) * big, at, turn)
            b.bar(c[0], c[1], r * big, (0.018, 0.018, 0.02), 12, rough=0.75)
            for e, f in ((c[0], -1), (c[1], 1)):
                b.bar(e, e + (c[1] - c[0]) * 0.04 * f, r * big * 0.93, (0.022, 0.022, 0.024), 12, rough=0.8)
            n = (c[1] - c[0]) / np.linalg.norm(c[1] - c[0])
            disc(b, c[1] + n * 0.05 * big, n, r * 0.90 * big, (0.030, 0.030, 0.032))
            disc(b, c[1] + n * 0.08 * big, n, r * 0.62 * big, second)
            disc(b, c[1] + n * 0.11 * big, n, r * 0.22 * big, STEEL)
            disc(b, c[0] - n * 0.05 * big, -n, r * 0.90 * big, (0.030, 0.030, 0.032))
        for x in (-3.1, 3.0):
            a = b.turned(np.array([(x, y * 0.3, 0.9), (x, y * 1.5, 0.9)]) * big, at, turn)
            b.bar(a[0], a[1], 0.10 * big, DARK, 4)
    box(-4.45, 0, 2.3, 1.2, 2.8, 0.16, color)
    box(-4.45, 0, 1.9, 0.9, 2.7, 0.12, second)
    box(4.75, 0, 0.35, 1.1, 3.9, 0.16, second)
    for y in (-1, 1):
        box(4.7, y * 1.95, 0.35, 1.3, 0.12, 0.7, color)
    box(-1.5, 0, 2.0, 1.4, 0.6, 0.75, color, 0.6)
    b.ball(b.turned(np.array([(0.15 * big, 0, 2.15 * big)]), at, turn)[0], 0.46 * big, second, 8, rough=0.2, coat=1.0)


def disc(b, at, n, r, color, parts=12, **k):
    u = np.cross(n, (0, 0, 1.0) if abs(n[2]) < 0.9 else (1.0, 0, 0))
    u = u / np.linalg.norm(u)
    w, t = np.cross(n, u), np.linspace(0, 2 * math.pi, parts, endpoint=False)
    b.add(np.vstack([[at], at + r * (np.outer(np.cos(t), u) + np.outer(np.sin(t), w))]), np.tile(n, (parts + 1, 1)), [(0, 1 + i, 1 + (i + 1) % parts) for i in range(parts)], color, **{"rough": 0.5, **k})


def flag(b, x, y, z, h, colors, wind=0.45, size=1.0, style=0, base=True):
    """A pole with a cloth that waves; three stripes, halves or squares"""
    if not style and tuple(colors) in ((RED, WHITE, WHITE), (WHITE, RED, WHITE)):              # these would be flags of countries
        colors = (ORANGE, DARK, ORANGE)
    if base:
        b.cylinder((x, y, z), 0.55 * size, h, (0.70, 0.71, 0.72), 6, r2=0.32 * size, rough=0.3, metal=0.6)
        b.ball((x, y, z + h + 0.5), 0.8 * size, SUN, 6, rough=0.3)
    l, t, w = 17 * size, 10.5 * size, wind + b.rng.uniform(-0.2, 0.2)
    u, v, ph = np.linspace(0, 1, 10), np.linspace(0, 1, 7 if style else 4), b.rng.uniform(0, 6)
    U, V = np.meshgrid(u, v)
    side = 1.9 * size * U ** 0.7 * np.sin(U * 7.5 + ph + V)
    P = np.stack([x + math.cos(w) * U * l - math.sin(w) * side, y + math.sin(w) * U * l + math.cos(w) * side, z + h - 0.4 - t * (1 - V) - 2.6 * size * U ** 1.6 + 0.5 * side], 2)
    C = np.array(colors, float)
    pick = (lambda i, j: C[(i // 2 + j // 2) % 2]) if style else (lambda i, j: C[(2 - i) % len(C)])
    skin(b, P, pick, rough=0.75, shade=0.95)


def feather(b, x, y, turn, color, second, h=22.0):
    """A tall banner shaped like a feather"""
    c, s, t = math.cos(turn), math.sin(turn), np.linspace(0, 1, 9)
    b.bar((x, y, 0), (x, y, h), 0.25, DARK, 5)
    wide = 5.2 * np.minimum(1, (1.02 - t) * 3.2) ** 0.6
    P = np.stack([np.stack([x + c * w, y + s * w, 2.5 + (h - 2.5) * t], 1) for w in (0 * t, wide)], 1)
    skin(b, P, lambda i, j: np.where(((i >= 3) & (i < 5))[..., None], np.array(second), np.array(color)), rough=0.7, shade=0.95)


def bunting(b, p, q, drop, colors, step=4.2):
    """A string with little flags between two places"""
    p, q = np.asarray(p, float), np.asarray(q, float)
    n = max(int(np.linalg.norm(q - p) / step), 3)
    t = np.linspace(0, 1, n * 2 + 1)[:, None]
    way = p + (q - p) * t - (0, 0, 1) * (4 * drop * t * (1 - t))
    for i in range(0, 2 * n, 4):
        b.bar(way[i], way[min(i + 4, 2 * n)], 0.10, (0.5, 0.5, 0.5), 3)
    side = np.cross((q - p) / np.linalg.norm(q - p), (0, 0, 1))
    for i in range(n):
        a, c = way[2 * i], way[2 * i + 2]
        a, c = a + (c - a) * 0.1, c - (c - a) * 0.1
        low = (a + c) / 2 - (0, 0, 4.4) + side * b.rng.uniform(-1.2, 1.2)
        b.add([a, c, low], np.tile(np.cross(c - a, low - a), (3, 1)), [(0, 1, 2)], colors[i % len(colors)], rough=0.7, shade=0.95)


def tyres(b, way, colors, high=3, r=2.3):
    """A wall of stacks of tyres along a way"""
    one, k = [], 1.55
    for i in range(high):
        one += [(r * 0.80, i * k), (r, i * k + 0.35), (r, i * k + 1.15), (r * 0.80, i * k + 1.52)]
    way = np.asarray(way, float)
    for i, (x, y) in enumerate(way):
        c = colors[(i // 5) % len(colors)]
        b.lathe((x, y, 0), one, c, 9, rough=0.6)
        disc(b, np.array((x, y, high * k)), np.array((0, 0, 1.0)), r * 0.82, np.array(c) * 0.75, 9)
        disc(b, np.array((x, y, high * k + 0.05)), np.array((0, 0, 1.0)), r * 0.45, (0.012, 0.012, 0.012), 8)


def kerb(b, p, q, inside, colors=(RED, WHITE), step=8.0, wide=7.0, h=1.0):
    """Raised blocks in two colours from p to q; inside = the direction in which it slopes down to the road"""
    p, q, n = np.asarray(p, float), np.asarray(q, float), np.append(np.asarray(inside, float), 0)
    m = max(int(np.linalg.norm(q - p) / step), 1)
    for i in range(m):
        a, c = np.append(p + (q - p) * i / m, 0), np.append(p + (q - p) * (i + 1) / m, 0)
        up, col = (0, 0, h), colors[i % 2]
        skin(b, [[a + n * wide / 2 + (0, 0, 0.12), c + n * wide / 2 + (0, 0, 0.12)], [a - n * wide * 0.3 + up, c - n * wide * 0.3 + up], [a - n * wide / 2, c - n * wide / 2]], col, rough=0.55, shade=0.95)


def rail(b, way, h=5.0, id=4, fence=0.0):
    """Boards with painted arrows along a way (seen from the left of the way), over them posts and wires"""
    way = np.asarray(way, float)
    for a, c in zip(way, way[1:]):
        sheet(b, a, c, 0.0, h, id)
        d = (c - a) / np.linalg.norm(c - a)
        b.box((*((a + c) / 2 + (d[1] * 0.9, -d[0] * 0.9)), h), (np.linalg.norm(c - a), 1.8, 0.5), WHITE, math.atan2(d[1], d[0]), bottom=True)
        if fence:
            m = max(int(np.linalg.norm(c - a) / 14), 1)
            for i in range(m + 1):
                p = a + (c - a) * i / m + (d[1] * 1.6, -d[0] * 1.6)
                b.bar((*p, 0), (*p, fence), 0.28, STEEL, 5, metal=0.6, rough=0.4)
            for z in np.linspace(h + 2.5, fence - 0.3, 5):
                b.bar((*a, z), (*c, z), 0.09, (0.5, 0.52, 0.55), 3)


def tree(b, x, y, z, h, color):
    b.cylinder((x, y, z - 2), h * 0.045, h * 0.66, (0.13, 0.08, 0.045), 6, r2=h * 0.022)
    for i in range(4):
        d = np.clip(b.rng.normal(size=3), -1.1, 1.1) * (0.11, 0.11, 0.05) * h
        b.ball((x + d[0], y + d[1], z + (0.55 + 0.09 * i) * h + d[2]), h * b.rng.uniform(0.18, 0.27) * (1.15 - 0.12 * i), np.array(color) * b.rng.uniform(0.8, 1.25), 10, bumps=0.2, pattern=21, rough=0.9)


def balloon(b, at, r, colors, style=0, n=24):
    """A hot air balloon; at = the middle of its round part"""
    t, a = np.linspace(0, 1, 17), np.linspace(0, 2 * math.pi, n + 1)
    f = t * math.pi * 0.86 + math.pi * 0.14
    rad, high = np.sin(f) * np.where(f > math.pi / 2, 1, 1) * r, -np.cos(f) * r * np.where(f < math.pi / 2, 1.28, 1.0)
    rad = np.where(f < math.pi / 2, r * np.sin(f) ** 0.85, rad)
    bulge = 1 + 0.018 * np.abs(np.sin(a * n / 2 / 2))
    P = np.stack([at[0] + np.outer(rad, np.cos(a) * bulge), at[1] + np.outer(rad, np.sin(a) * bulge), at[2] + np.repeat(high[:, None], n + 1, 1)], 2)
    C = np.array(colors, float)
    m = len(C)
    way = [lambda i, j: C[(j // 2) % m], lambda i, j: C[((i + np.abs(j % 6 - 3)) // 3) % m], lambda i, j: np.where(((i > 6) & (i < 11))[..., None], C[(j // 3) % (m - 1) + 1], C[0]), lambda i, j: C[(i // 3 + j // 4) % m]][style]
    skin(b, P[:, ::-1], way, rough=0.55, shade=1.0)
    low = at[2] + high[0]
    b.box((at[0], at[1], low - r * 0.62), (r * 0.24, r * 0.24, r * 0.2), (0.26, 0.14, 0.06), 0.4, bottom=True, pattern=3)
    for k in range(4):
        q = k * math.pi / 2 + 0.4 + math.pi / 4
        b.bar((at[0] + r * 0.16 * math.cos(q), at[1] + r * 0.16 * math.sin(q), low - r * 0.43), (at[0] + rad[0] * math.cos(q), at[1] + rad[0] * math.sin(q), low), r * 0.012, DARK, 3)


# ---- buildings
def stand(b, x, y, turn, long, rows, seats, roof=True):
    """Seats full of people, rising to the back. x, y = the middle of its front"""
    at, r = frame(x, y, turn), b.rng
    way = lambda d, u, z: at(u, d, z)
    deep, top = rows * DEEP, FOOT + rows * RISE
    n = max(int(round(long / 46)), 1)
    w = long / n
    c, s = math.cos(turn), math.sin(turn)
    A, B = at(-long / 2, 0, 0)[:2], at(long / 2, 0, 0)[:2]
    sheet(b, A, B, 0, FOOT, 5, shade=0.95)
    for k in range(rows):
        d, z = k * DEEP, FOOT + k * RISE
        for i in range(n):
            u0, u1 = -long / 2 + i * w + 1.8, -long / 2 + (i + 1) * w - 1.8
            b.quad([at(u0, d, z), at(u1, d, z), at(u1, d, z + RISE), at(u0, d, z + RISE)], seats[i % len(seats)], pattern=36, id=k, rough=0.8, shade=0.62 if roof and k > rows * 0.45 else 0.85)
        b.quad([at(-long / 2, d, z + RISE), at(long / 2, d, z + RISE), at(long / 2, d + DEEP, z + RISE), at(-long / 2, d + DEEP, z + RISE)], (0.22, 0.22, 0.23), shade=0.8)
        for i in range(n + 1):                                       # stairs between the blocks
            u, h = -long / 2 + i * w, 1.8 if 0 < i < n else 1.8
            b.quad([at(u - h, d + 0.05, z), at(u + h, d + 0.05, z), at(u + h, d + 0.05, z + RISE * 0.5), at(u - h, d + 0.05, z + RISE * 0.5)], SUN if k % 1 == 0 and roof else (0.6, 0.6, 0.6), shade=0.8)
            b.quad([at(u - h, d + 0.05, z + RISE * 0.5), at(u + h, d + 0.05, z + RISE * 0.5), at(u + h, d + 0.05, z + RISE), at(u - h, d + 0.05, z + RISE)], (0.40, 0.40, 0.41), shade=0.8)
        for e in (-1, 1):                                            # its sides
            q = [at(e * long / 2, d, 0), at(e * long / 2, d + DEEP, 0), at(e * long / 2, d + DEEP, z + RISE + 2.4), at(e * long / 2, d, z + RISE + 2.4)]
            b.quad(q[::e], np.array(seats[0]) * 0.9 if k % 4 else WHITE, rough=0.6, shade=0.9)
    b.quad([at(long / 2, deep, 0), at(-long / 2, deep, 0), at(-long / 2, deep, top + 6), at(long / 2, deep, top + 6)], (0.45, 0.46, 0.48))
    b.quad([at(-long / 2, deep - 0.5, top), at(long / 2, deep - 0.5, top), at(long / 2, deep - 0.5, top + 6), at(-long / 2, deep - 0.5, top + 6)], WHITE, shade=0.8)
    b.bar(at(-long / 2, -0.4, FOOT + 2.4), at(long / 2, -0.4, FOOT + 2.4), 0.22, WHITE, 5)
    if not roof:
        for i in range(n + 1):
            flag(b, *at(-long / 2 + i * w, deep, top + 4), 22, TEAMS[i % 8] + (WHITE,), size=1.0)
        return
    t = np.linspace(0, 1, 9)                                         # the roof: a bent wing that hangs over the upper rows
    d, z = deep + 6 - t * deep * 0.80, top + 17 + 15 * np.sin(t * 1.9) - 3 * t
    m = n * 2
    for lift, col in ((0.0, lambda i, j: np.where((j % 4 == 0)[..., None], np.array((0.55, 0.57, 0.60)), np.array((0.70, 0.71, 0.72)))), (2.4, lambda i, j: np.where(((j // 2) % 3 == 1)[..., None], np.array(BLUE), np.array(WHITE)))):
        P = np.array([[at(-long / 2 - 6 + (long + 12) * j / m, dd, zz + lift) for j in range(m + 1)] for dd, zz in zip(d, z)])
        skin(b, P if not lift else P[:, ::-1], col, rough=0.45, shade=0.8 if not lift else 1.0)
    P, Q = at(-long / 2 - 6, d[-1], 0), at(long / 2 + 6, d[-1], 0)
    sheet(b, P[:2], Q[:2], z[-1] - 2.0, z[-1] + 4.4, 6, shade=1.0)
    for e in (-1, 1):
        for i in range(8):
            q = [at(e * (long / 2 + 6), d[i], z[i] - 0.3), at(e * (long / 2 + 6), d[i + 1], z[i + 1] - 0.3), at(e * (long / 2 + 6), d[i + 1], z[i + 1] + 2.8), at(e * (long / 2 + 6), d[i], z[i] + 2.8)]
            b.quad(q[::-e], SUN)
    for i in range(n + 1):                                           # what carries it
        u = -long / 2 + i * w
        b.bar(at(u, deep + 1, 0), at(u, deep + 1, top + 20), 1.3, WHITE, 8, rough=0.4)
        b.bar(at(u, deep + 1, top + 2), at(u, deep * 0.52, top + 28.6), 0.8, WHITE, 6, rough=0.4)
        b.bar(at(u, deep * 0.99, top + 20), at(u, deep * 0.23, z[-1] - 0.6), 0.6, STEEL, 6, rough=0.4)
        flag(b, *at(u, d[7], z[7] + 2), 22, TEAMS[(i * 3) % 8] + (WHITE,), size=1.05, style=1 if i % 4 == 2 else 0)


def pits(b):
    """The pit building: garages with light in them, over them a terrace, glass and a roof like a wing"""
    r, y0, n, w = b.rng, 338.0, 14, 34.0
    x0, x1 = -n * w / 2, n * w / 2
    for i in range(n):
        x, (one, two) = x0 + (i + 0.5) * w, TEAMS[i % 8]
        a, c, lo, hi = x - w / 2 + 2.2, x + w / 2 - 2.2, y0, y0 + 40
        inside = dict(rough=0.6)
        b.quad([(a, hi, 0), (c, hi, 0), (c, hi, 17), (a, hi, 17)][::-1], (0.30, 0.31, 0.33), shade=0.55, **inside)
        b.quad([(a, hi - 0.3, 5), (c, hi - 0.3, 5), (c, hi - 0.3, 11), (a, hi - 0.3, 11)][::-1], one, shade=0.6, **inside)
        b.quad([(a, hi - 0.4, 11.2), (c, hi - 0.4, 11.2), (c, hi - 0.4, 12.2), (a, hi - 0.4, 12.2)][::-1], two, shade=0.6, **inside)
        for q in (a, c):
            b.quad([(q, lo, 0), (q, hi, 0), (q, hi, 17), (q, lo, 17)], np.array(one) * 0.6 + 0.08, shade=0.8, **inside)
        b.quad([(a, lo, 0.15), (c, lo, 0.15), (c, hi, 0.15), (a, hi, 0.15)], (0.42, 0.43, 0.45), rough=0.2, shade=0.9)
        b.quad([(a, lo, 17), (c, lo, 17), (c, hi, 17), (a, hi, 17)][::-1], (0.35, 0.35, 0.36), shade=0.6)
        for v in (lo + 5, lo + 17, lo + 30):
            b.box((x, v, 16.3), (w - 10, 1.4, 0.5), (3.6, 3.4, 3.0), 0, pattern=255, bottom=True)
        b.box((x - w / 2, y0 + 1.5, 0), (4.4, 4.5, 18), WHITE, 0, rough=0.5)
        b.box((x - w / 2, y0 - 1.0, 3), (2.6, 0.7, 11), two, 0, rough=0.5, bottom=True)
        b.box((x, y0 + 0.6, 14.2), (w - 4.4, 1.2, 3.6), np.array(one) * 1.1, 0, rough=0.5, bottom=True)
        b.box((x, y0 - 0.2, 15.4), (w - 9, 0.4, 1.1), two, 0, rough=0.5, bottom=True)
        if i % 4 != 3:
            racer(b, (x + r.uniform(-3, 3), y0 + r.uniform(-6, 3), 0.2), -math.pi / 2 + r.uniform(-0.15, 0.15), one, two, 2.1)
        for k in range(int(r.integers(3, 6))):
            person(b, x + r.uniform(-13, 13), y0 + r.uniform(-9, 14), 0, one, r.uniform(0, 6), r.random() < 0.2, 5.4)
        for k in range(3):
            b.lathe((a + 3 + 4.4 * k, y0 + 26, 0), [(1.6, 0), (2.0, 0.4), (2.0, 5.6), (1.6, 6)], (0.02, 0.02, 0.022), 8, rough=0.7)
    b.box((x1, y0 + 1.5, 0), (4.4, 4.5, 18), WHITE, 0, rough=0.5)
    long, mid = x1 - x0 + 6, (x0 + x1) / 2
    b.box((mid, y0 + 42, 0), (long, 3, 60), (0.52, 0.53, 0.55), 0)
    for e in (x0 - 2.5, x1 + 2.5):
        b.box((e, y0 + 21, 0), (1.6, 42, 58), WHITE, 0, rough=0.6)
    b.box((mid, y0 + 19, 18), (long + 8, 52, 2.6), WHITE, 0, rough=0.5, bottom=True)
    sheet(b, (x1 + 7, y0 - 7.2), (x0 - 7, y0 - 7.2), 18.2, 20.6, 6)
    b.bar((x0 - 6, y0 - 6, 24.5), (x1 + 6, y0 - 6, 24.5), 0.25, STEEL, 5, metal=0.6)
    for x in np.arange(x0 - 6, x1 + 7, 9.7):
        b.bar((x, y0 - 6, 20), (x, y0 - 6, 24.5), 0.2, STEEL, 4, metal=0.6)
    for k in range(75):                                              # people on the terrace
        person(b, r.uniform(x0, x1), y0 + r.uniform(-4.5, 1), 20.6, TEAMS[r.integers(8)][r.integers(2)], -math.pi / 2, r.random() < 0.35, 4.6)
    for z, back in ((20.6, 6), (40.6, 2)):
        sheet(b, (x1, y0 + back), (x0, y0 + back), z, z + 15.5, 10, rough=0.08)
        b.box((mid, y0 + back + 14, z + 15.5), (long + 3, 36, 4.5), WHITE, 0, rough=0.5, bottom=True)
        b.box((mid, y0 + back - 4.2, z + 16.3), (long + 3, 0.7, 2.4), BLUE if z < 30 else RED, 0, rough=0.5, bottom=True)
    t = np.linspace(0, 1, 9)                                         # the roof
    Y, Z = y0 - 16 + 66 * t, 74 - 10 * np.sin(t * 2.6) + 5 * t
    for lift, c in ((0, (0.55, 0.57, 0.6)), (2.2, WHITE)):
        P = np.array([[(x, yy, zz + lift) for x in np.linspace(x0 - 14, x1 + 14, 29)] for yy, zz in zip(Y, Z)])
        skin(b, P if lift else P[:, ::-1], lambda i, j: np.where(((j // 2) % 7 == 3)[..., None], np.array(ORANGE), np.array(c)), rough=0.4)
    sheet(b, (x1 + 14, y0 - 16), (x0 - 14, y0 - 16), 73, 77, 6)
    for x in np.linspace(x0, x1, 8):
        b.bar((x, y0 - 5.5, 20), (x, y0 - 9, 71), 0.8, WHITE, 8, rough=0.35)
    for i, x in enumerate(np.linspace(x0 + 10, x1 - 10, 9)):
        flag(b, x, y0 - 10, 74, 24, TEAMS[(i * 5 + 1) % 8] + (WHITE,), size=1.05, style=int(i % 4 == 0))
    # the wall between the pit lane and the track, with little roofs for the teams
    for i in (0, 4):
        x, (one, two) = -204 + 102 * i, TEAMS[(i * 3 + 2) % 8]
        b.box((x, 291, 0), (24, 6, 0.8), (0.4, 0.4, 0.42), 0)
        for q in (-11, 11):
            b.bar((x + q, 294, 0), (x + q, 294, 11), 0.35, DARK, 5)
        skin(b, [[(x - 13, 286, 10.6), (x + 13, 286, 10.6)], [(x - 13, 290, 12.0), (x + 13, 290, 12.0)], [(x - 13, 296, 11.2), (x + 13, 296, 11.2)]], lambda i, j: np.array([one, two])[i], rough=0.5, shade=0.95)
        b.box((x, 293.5, 5.6), (20, 0.6, 3), DARK, 0, rough=0.2, bottom=True)
        for q in (-7, 0, 7):
            b.box((x + q, 293.1, 6), (5, 0.1, 2.2), (0.12, 0.55, 0.95) if q else (0.9, 0.75, 0.2), 0, pattern=255)
            person(b, x + q + r.uniform(-1, 1), 290.5, 0.8, one, math.pi / 2, False, 3.4)
    # the tower
    x, y = x1 + 42, y0 + 24
    b.cylinder((x, y, 0), 15, 88, WHITE, 24, r2=12.5, rough=0.5)
    for k in range(7):
        a = -math.pi * 0.5 - 0.75 + 0.25 * k
        p, q = np.array((x + 14.9 * math.cos(a), y + 14.9 * math.sin(a), 6)), np.array((x + 12.9 * math.cos(a), y + 12.9 * math.sin(a), 82))
        if k % 2 == 0:
            b.bar(p, q, 0.9, BLUE if k != 2 else SUN, 5, rough=0.4)
    b.lathe((x, y, 82), [(12.5, 0), (24, 8), (24.5, 10)], (0.75, 0.75, 0.74), 24, rough=0.4)
    b.lathe((x, y, 92), [(23, 0), (26, 13)], (0.02, 0.05, 0.08), 24, smooth=False, rough=0.05, coat=1.0)
    for k in range(12):
        a = k * math.pi / 6
        b.bar((x + 23.1 * math.cos(a), y + 23.1 * math.sin(a), 92), (x + 26.1 * math.cos(a), y + 26.1 * math.sin(a), 105), 0.45, WHITE, 4)
    b.lathe((x, y, 105), [(27, 0), (28, 1.2), (27, 3), (10, 6), (0.1, 6.5)], RED, 24, rough=0.35, coat=0.6)
    b.bar((x, y, 110), (x, y, 140), 0.7, WHITE, 6)
    flag(b, x, y, 111, 30, (ORANGE, DARK, ORANGE), size=1.3, base=False)


def truss(b, p, q, wide, color, n):
    """A lattice of bars from p to q, wide = its thickness"""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = (q - p) / np.linalg.norm(q - p)
    u = np.cross(d, (0, 0, 1.0) if abs(d[2]) < 0.9 else (1.0, 0, 0))
    u = u / np.linalg.norm(u) * wide / 2
    v = np.cross(d, u)
    c = [u + v, u - v, -u - v, v - u]
    for a in range(4):
        b.bar(p + c[a], q + c[a], 0.55, color, 6, rough=0.35, metal=0.3)
        for i in range(n):
            f = lambda k: p + (q - p) * k / n
            b.bar(f(i) + c[a if i % 2 else (a + 1) % 4], f(i + 1) + c[(a + 1) % 4 if i % 2 else a], 0.30, color, 4, rough=0.35, metal=0.3)


def gantry(b, x):
    """The start: two towers, a bridge with the lights, squares in black and white"""
    for y in (-86, 86):
        truss(b, (x, y, 0), (x, y, 92), 9, WHITE, 9)
        b.box((x, y, 0), (17, 17, 5), SUN, 0, rough=0.5)
        b.box((x, y, 92), (13, 13, 2), RED, 0, bottom=True)
        flag(b, x, y, 94, 26, (TEAL, WHITE, TEAL) if y > 0 else (BLUE, WHITE, SUN), size=1.3)
        for z in (12, 38):                                           # tall coloured panels on the towers
            sheet(b, (x - 5.4, y + 5), (x - 5.4, y - 5), z, z + 22, 7)
    truss(b, (x, -86, 74), (x, 86, 74), 14, WHITE, 16)
    s = math.copysign(1, x)
    for f in (-1, 1):
        a, c = (x + 7.8 * f, -80 * f), (x + 7.8 * f, 80 * f)
        a, c = ((x - 7.8, 80), (x - 7.8, -80)) if f < 0 else ((x + 7.8, -80), (x + 7.8, 80))
        sheet(b, a, c, 74, 83, 1)
        sheet(b, a, c, 66, 73.4, 6)
    b.box((x - 9.5, 0, 45), (2.4, 78, 19.5), DARK, 0, bottom=True, rough=0.4)          # the lights
    for y in (-30, 30):
        b.bar((x - 9.5, y, 64), (x - 7, y, 68), 0.7, STEEL, 6)
    for i in range(5):
        for k in range(2):
            y, z = -30 + 15 * i, 49.8 + 9.2 * k
            disc(b, np.array((x - 10.8, y, z)), np.array((-1.0, 0, 0)), 3.9, (0.10, 0.10, 0.11), 18)
            disc(b, np.array((x - 10.95, y, z)), np.array((-1.0, 0, 0)), 3.3, (3.4, 0.10, 0.04) if k else (0.16, 0.010, 0.008), 18, pattern=255)
            b.quad([(x - 10.9, y - 3.6, z + 3.7), (x - 10.9, y + 3.6, z + 3.7), (x - 14, y + 3.0, z + 3.9), (x - 14, y - 3.0, z + 3.9)], (0.02, 0.02, 0.02))


def arch(b, x):
    """A coloured arch over the road on the other side, with a way for people to cross"""
    t = np.linspace(0, math.pi, 33)
    cy, cz = 94 * np.cos(t), 96 * np.sin(t) ** 0.85
    for k, (ro, half) in enumerate(((1.0, 9), )):
        inn, out = np.stack([cy, cz], 1), np.stack([cy * 1.13, cz * 1.13], 1)
        ring = lambda Q, X: [(X, q[0], max(q[1], 0)) for q in Q]
        col = lambda i, j: np.array([RED, WHITE, BLUE, WHITE, SUN, WHITE])[(j // 2) % 6]
        skin(b, [ring(out, x + half), ring(inn, x + half)], col, rough=0.4, coat=0.4, shade=0.95)
        skin(b, [ring(inn, x - half), ring(out, x - half)], col, rough=0.4, coat=0.4, shade=0.95)
        skin(b, [ring(out, x - half), ring(out, x + half)], col, rough=0.4, coat=0.4, shade=1.0)
        skin(b, [ring(inn, x + half), ring(inn, x - half)], col, rough=0.4, shade=0.6)
    b.box((x, 0, 54), (13, 172, 2.4), WHITE, 0, bottom=True)
    sheet(b, (x + 6.8, -84), (x + 6.8, 84), 50, 58, 1)
    sheet(b, (x + 6.9, -80), (x + 6.9, 80), 45, 50, 6)
    for i in range(34):
        person(b, x + b.rng.uniform(-4, 5), b.rng.uniform(-76, 76), 56.4, TEAMS[b.rng.integers(8)][0], 0.0, b.rng.random() < 0.4, 4.0)
    b.bar((x + 6.8, -84, 60), (x + 6.8, 84, 60), 0.25, STEEL, 5)


def truck(b, x, y, turn, one, two, id):
    """A long lorry of a team"""
    def box(u, v, z, l, w, h, c, **k):
        p = b.turned(np.array([(u, v, z)], float), (x, y, 0), turn)[0]
        b.box(p, (l, w, h), c, turn, bottom=True, **{"rough": 0.35, "coat": 0.6, **k})
    box(-7, 0, 3.0, 40, 8.4, 13, one)
    box(-7, 0, 16, 40.4, 8.8, 0.8, two)
    c, s = math.cos(turn), math.sin(turn)
    p = lambda u, v: (x + c * u - s * v, y + s * u + c * v)
    sheet(b, p(-26, -4.35), p(12, -4.35), 5, 13, id, coat=0.6)
    sheet(b, p(12, 4.35), p(-26, 4.35), 5, 13, id, coat=0.6)
    box(19.5, 0, 2.2, 9, 8, 6, two)
    box(18.6, 0, 8.2, 7.2, 7.8, 5.6, two, taper=0.9)
    box(20.5, 0, 9.2, 5.2, 8.1, 2.8, (0.02, 0.03, 0.04), rough=0.08, coat=1.0)
    box(23.9, 0, 3.0, 0.6, 6, 1.6, STEEL)
    for u in (-22, -17.5, -13, 14, 21):
        for v in (-1, 1):
            q = np.array([(*p(u, v * 2.6), 2.0), (*p(u, v * 4.3), 2.0)])
            b.bar(q[0], q[1], 2.0, (0.02, 0.02, 0.022), 12, rough=0.8)
            m = np.append(np.array((-s, c)) * v, 0.0)
            disc(b, q[1] + m * 0.05, m, 1.95, (0.025, 0.025, 0.027))
            disc(b, q[1] + m * 0.1, m, 1.1, STEEL, metal=0.6)


def tent(b, x, y, size, turn, one, two, wall=9.0, high=13.0):
    """A tent with a pointed roof in stripes"""
    n, t = 16, np.linspace(0, 1, 7)
    a = np.linspace(0, 2 * math.pi, n + 1) + math.pi / 4
    edge = size / 2 / np.maximum(np.abs(np.cos(a)), np.abs(np.sin(a)))
    c, s = math.cos(turn), math.sin(turn)
    X, Y = np.outer(1 - t, edge * np.cos(a)), np.outer(1 - t, edge * np.sin(a))
    P = np.stack([x + c * X - s * Y, y + s * X + c * Y, wall + np.repeat((high * t ** 1.7)[:, None], n + 1, 1)], 2)
    skin(b, P[:, ::-1], lambda i, j: np.where((j % 2 == 0)[..., None], np.array(one), np.array(two)), rough=0.75, shade=1.0)
    skin(b, [P[0] - (0, 0, 2.2), P[0]], lambda i, j: np.where((j % 2 == 1)[..., None], np.array(one), np.array(two)), rough=0.75, shade=0.9)
    for q in range(4):
        i = q * 4
        b.bar((*P[0, i, :2], 0), (*P[0, i, :2], wall), 0.45, WHITE, 5)
    skin(b, [[(*P[0, i, :2], 0) for i in range(4, 13)], [(*P[0, i, :2], wall) for i in range(4, 13)]], np.array(WHITE) * 0.9, rough=0.8, shade=0.75)
    flag(b, x, y, wall + high - 1, 7, (one, two), size=0.45)


def screen(b, x, y, turn, wide=104.0, high=58.0, foot=26.0):
    """The big screen: it shows the race"""
    at = frame(x, y, turn)
    b.box(at(0, 4, foot - 3), (7, wide + 6, high + 6), DARK, turn, bottom=True, rough=0.5)
    sheet(b, at(-wide / 2, 0, 0)[:2], at(wide / 2, 0, 0)[:2], foot, foot + high, 0)
    b.box(at(0, 4, foot + high + 3), (9, wide + 10, 5), SUN, turn, bottom=True)
    b.box(at(0, 3, 0), (13, wide * 0.92, 5), WHITE, turn)
    for u in (-wide * 0.36, wide * 0.36):
        truss(b, at(u, 5, 0), at(u, 5, foot), 8, WHITE, 3)
        b.bar(at(u, 30, 0), at(u, 8, foot + high * 0.7), 1.0, STEEL, 6)
    for i, u in enumerate((-wide / 2, wide / 2)):
        flag(b, *at(u, 5, foot + high + 8), 16, TEAMS[i + 1] + (WHITE,), size=0.9)


# ---- the land
def bump(x, y, cx, cy, sx, sy, h):
    return h * np.exp(-((x - cx) / sx) ** 2 - ((y - cy) / sy) ** 2)


def step(v, a, c):
    t = np.clip((v - a) / (c - a), 0, 1)
    return t * t * (3 - 2 * t)


def land(x, y):
    """Height of the land near the track (below 0 = the flat floor is seen)"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    out = np.maximum(np.maximum(np.abs(x) - 440, np.abs(y) - 445), 0)
    flat = step(out, 0, 260)
    z = flat * (46 + 16 * np.sin(x * 0.011 + 1.0) * np.cos(y * 0.009) + 12 * np.sin(y * 0.017 + x * 0.006))
    z = z + step(x, 470, 760) * bump(x, y, 860, 40, 300, 420, 92)
    z = z + bump(x, y, -840, 640, 230, 260, 60) + bump(x, y, 700, -760, 300, 200, 50)
    z = z * (1 - 0.9 * step(-x, 440, 520) * np.exp(-(y / 110.0) ** 2))                  # the valley in which the road comes in the west
    return np.where(flat <= 0, -4.0, z - 1.5)


def far_land(x, y):
    q, a = np.hypot(x, y), np.arctan2(y, x)
    ridge = 0.5 + 0.22 * np.sin(3 * a + 0.6) + 0.18 * np.sin(5 * a + 2.1) + 0.12 * np.sin(11 * a + 0.4) + 0.05 * np.sin(23 * a)
    h = 40 + 330 * ridge * step(q, 1100, 2900) + 38 * np.sin(x * 0.0045 + 1) * np.cos(y * 0.0052) * step(q, 1000, 1500)
    return h * step(q, 930, 1250) - 6


def grass(x, y, z):
    f = 0.5 + 0.5 * np.sin(x * 0.013 + 2.2 * np.sin(y * 0.011)) * np.cos(y * 0.015 + 1.4 * np.sin(x * 0.007))
    light, deep, dry = np.array((0.155, 0.300, 0.030)), np.array((0.060, 0.170, 0.022)), np.array((0.30, 0.31, 0.060))
    c = deep + (light - deep) * f[:, None]
    return c + (dry - c) * (0.45 * np.clip(np.sin(x * 0.0031 + 1.3) * np.sin(y * 0.0037 + 0.4), 0, 1))[:, None]


def road_up(b):
    """The road that climbs the hill in the east, and the racing cars on it"""
    key = np.array([(424, 0), (510, 0), (585, 0), (640, 2), (690, 26), (722, 74), (752, 128), (800, 142), (836, 100), (838, 40), (846, -30), (880, -90), (930, -128), (985, -150)], float)
    u = np.linspace(0, len(key) - 1, 129)
    i = np.minimum(u.astype(int), len(key) - 2)
    f, m = (u - i)[:, None], np.gradient(key, axis=0)               # a smooth way through all places
    way = key[i] * (1 + 2 * f) * (1 - f) ** 2 + m[i] * f * (1 - f) ** 2 + key[i + 1] * f * f * (3 - 2 * f) + m[i + 1] * f * f * (f - 1)
    d = np.gradient(way, axis=0)
    d /= np.hypot(*d.T)[:, None]
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    half = 26 + 0 * u
    def strip(lo, hi, lift, color, **k):
        P = []
        for w in np.linspace(lo, hi, 4 if hi - lo > 9 else 2):
            p = way + n * w
            P.append(np.column_stack([p, np.maximum(land(*p.T), 0) + lift]))
        skin(b, np.array(P)[::-1], color, shade=1.0, **k)
    strip(-26, 26, 1.6, np.array(TAR) * 1.5, pattern=3, rough=0.7)
    both = lambda A, B: lambda i, j: np.where((j // 1 % 2 == 0)[..., None], np.array(A), np.array(B))
    strip(-32, -26, 2.2, both(RED, WHITE), rough=0.6)
    strip(26, 32, 2.2, both(RED, WHITE), rough=0.6)
    strip(-25, -23.6, 1.9, WHITE)
    strip(23.6, 25, 1.9, WHITE)
    for e in (-1, 1):                                                # rails at its side, in pieces
        p = way + n * 41 * e
        z = np.maximum(land(*p.T), 0)
        for i in range(0, 126, 3):
            b.quad([(*p[i], z[i] - 1), (*p[i + 3], z[i + 3] - 1), (*p[i + 3], z[i + 3] + 6), (*p[i], z[i] + 6)], (BLUE, WHITE, SUN, WHITE)[(i // 3) % 4], rough=0.5, shade=0.95)
    for k, (i, side) in enumerate(((22, -9), (39, 8), (46, -6), (59, 9), (69, -8), (83, 6), (99, -7))):
        p = way[i] + n[i] * side
        racer(b, (*p, float(land(*p)) + 1.9), math.atan2(d[i, 1], d[i, 0]), *TEAMS[k % 8], 1.9)
    return way


def build(night=False):
    sky, ground = (0.44, 0.52, 0.64), (0.21, 0.20, 0.17)
    b, far = Builder(1000, sky, ground, 11), Builder(4000, sky, ground, 12)
    r = b.rng
    # the land
    a = np.arange(-1000, 1001, 25.0)
    b.ground_map(land, grass, -1000, 1000, 25, rough=0.95, pattern=37, id=20)
    way = road_up(b)
    t, q = np.linspace(0, 2 * math.pi, 121), np.concatenate([np.linspace(930, 1500, 9), np.linspace(1620, 3600, 14)])
    X, Y = np.outer(q, np.cos(t)), np.outer(q, np.sin(t))
    Z = far_land(X, Y)
    P = np.stack([X, Y, Z], 2)
    n = -np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    g = np.arange((len(q) - 1) * 121).reshape(len(q) - 1, 121)[:, :-1].ravel()
    far.add(P.reshape(-1, 3), n.reshape(-1, 3) * np.sign(n.reshape(-1, 3)[:, 2:] + 1e-9), np.concatenate([np.stack([g, g + 1, g + 122], 1), np.stack([g, g + 122, g + 121], 1)]), grass(*P.reshape(-1, 3).T), rough=0.95, shade=1.0, pattern=37, id=20)

    # south: the lane with cars, the main grandstand
    stand(b, 0, -352, math.pi / 2, 506, 17, [RED, SUN, BLUE, WHITE, BLUE, SUN])
    rail(b, [(-330, -334), (330, -334)][::1], 5.0, 4, 17)
    kerb(b, (-250, -243), (250, -243), (0, -1), (RED, WHITE))
    for i in range(10):
        racer(b, (-228 + 47 * i + r.uniform(-3, 3), -270 - 30 * (i % 2), 0.05), r.uniform(-0.03, 0.03), *TEAMS[(i * 3) % 8], 1.55)
    for i in range(9):                                               # people of the teams and somebody with a flag between the cars
        x = -200 + 47 * i
        person(b, x, -262 - 34 * (i % 2 == 0), 0, TEAMS[i % 8][0], math.pi / 2, i % 3 == 0, 3.6)
    for i, x in enumerate(np.linspace(-240, 240, 11)):
        feather(b, x, -340, 0.0, *TEAMS[(i * 3 + 1) % 8], 21)
    # north: the pits
    b.sky, b.ground = b.sky * 1.35, b.ground * 1.5                   # its front never sees the sun: the bright ground lights it
    pits(b)
    b.sky, b.ground = np.array(sky), np.array(ground)
    kerb(b, (250, 240), (-250, 240), (0, -1), (BLUE, WHITE))
    # east and west: gantry and arch, kerbs, walls of tyres, boards
    gantry(b, 300)
    arch(b, -322)
    for sx in (-1, 1):
        for sy in (-1, 1):
            hi = 236
            kerb(b, (sx * 247, sy * 78), (sx * 247, sy * hi), (-sx, 0))
            y = np.arange(100, 246, 4.7)
            bow = 262 + 26 * ((y - 100) / 146) ** 2
            tyres(b, np.column_stack([sx * bow, sy * y]), [(RED, WHITE, RED, WHITE), (BLUE, SUN), (ORANGE, WHITE), (TEAL, SUN)][(sx + 1) + (sy + 1) // 2], 4)
            w = [(sx * 340, sy * 82), (sx * 300, sy * 96), (sx * 284, sy * 150), (sx * 300, sy * 242)]
            rail(b, w if sx * sy < 0 else w[::-1], 5.5, 4, 0)
            for k in range(4):
                feather(b, sx * (292 + 3 * k), sy * (118 + 34 * k), sy * math.pi / 2, *TEAMS[(k * 3 + sx + sy + 2) % 8], 25)
            for k in range(3):                                       # flags along the road
                flag(b, sx * (352 + 44 * k), sy * 84, 0, 46, TEAMS[(k * 2 + sy + sx + 2) % 8] + (WHITE,), size=1.15, style=int(k == 1))
    for k in range(6):                                               # rails along the road in the east and in the west
        for sx in (-1, 1):
            p = [(sx * (340 + 40 * k), -78), (sx * (380 + 40 * k), -78)]
            for y, w in ((-78, p if sx > 0 else p[::-1]), (78, None)):
                w = [(p[0][0], y), (p[1][0], y)]
                w = w if (sx > 0) == (y < 0) else w[::-1]
                sheet(b, w[0], w[1], 0, 5.5, 4)
    for i in range(6):                                               # the race goes on: cars towards the hill, others come in through the arch
        racer(b, (345 + 38 * i, (-28, 14, -8, 30, -22, 10)[i], 0.05), r.uniform(-0.05, 0.05), *TEAMS[(i * 5 + 1) % 8], 1.7)
        racer(b, (-350 - 42 * i, (20, -24, 6, 34, -14, 16)[i], 0.05), r.uniform(-0.05, 0.05), *TEAMS[(i * 3 + 2) % 8], 1.7)
    # north-east: the big screen; south-west: a second stand in the sun
    screen(b, 382, 252, math.pi + math.atan2(250, 390))
    m = (-385, -262)
    stand(b, *m, math.atan2(262, 385), 178, 13, [TEAL, SUN, ORANGE, WHITE], False)
    # north-west: trucks and tents of the teams
    for i in range(5):
        truck(b, -338 - 13 * i, 158 + 33 * i, 0.10 + 0.05 * i, *TEAMS[(i * 3) % 8], 2)
    for i, (x, y, s) in enumerate(((-395, 150, 30), (-402, 196, 26), (-420, 240, 34), (-440, 292, 30), (-330, 345, 30), (-372, 378, 32), (-470, 180, 34), (-300, 390, 26))):
        tent(b, x, y, s, -0.4 + 0.1 * i, *[(RED, WHITE), (SUN, WHITE), (BLUE, WHITE), (TEAL, WHITE)][i % 4])
    # south-east: tents of the visitors, a balloon that stands on the ground
    for i, (x, y, s) in enumerate(((345, -150, 26), (382, -186, 30), (356, -224, 26), (430, -150, 30), (420, -240, 34), (330, -290, 26), (375, -320, 30))):
        tent(b, x, y, s, 0.3 - 0.13 * i, *[(ORANGE, WHITE), (BLUE, SUN), (WHITE, RED), (TEAL, WHITE)][i % 4])
    balloon(b, (520, -292, 112), 60, [RED, SUN, WHITE, BLUE], 0)
    balloon(b, (-640, 330, 190), 52, [BLUE, WHITE, SUN], 1)
    for k in range(110):                                             # people who walk about
        sx, sy = ((1, -1), (-1, 1), (1, 1))[k % 3]
        x, y = sx * r.uniform(306, 430), sy * r.uniform(100, 330)
        if (sx, sy) == (1, 1) and y > 160 and x < 400:
            continue
        person(b, x, y, 0, TEAMS[r.integers(8)][r.integers(2)], r.uniform(0, 6), r.random() < 0.3, 3.7)
    # strings with little flags
    cols = [RED, WHITE, SUN, BLUE, WHITE, TEAL]
    def poles(ps, h, drop):
        for p, q in zip(ps, ps[1:]):
            bunting(b, (*p, h), (*q, h), drop, cols)
        for p in ps:
            b.cylinder((*p, 0), 0.6, h + 1, WHITE, 6)
            b.ball((*p, h + 1.4), 1.0, SUN, 6)
    poles([(x, -346) for x in range(-270, 271, 60)], 27, 5)
    for sx in (-1, 1):
        poles([(sx * 290, -104), (sx * 281, -160), (sx * 290, -215), (sx * 304, -262)], 33, 6)
        poles([(sx * 290, 104), (sx * 281, 160), (sx * 290, 215), (sx * 304, 270)], 33, 6)
    # trees on the land
    greens = [(0.10, 0.24, 0.035), (0.15, 0.29, 0.04), (0.06, 0.17, 0.035), (0.24, 0.30, 0.04)]
    k = 0
    while k < 125:
        x, y = r.uniform(-930, 930, 2)
        if max(abs(x) - 470, abs(y) - 480) < 0 or np.min(np.hypot(*(way - (x, y)).T)) < 62 or (abs(y) < 120 and abs(x) < 660) or (abs(y) < 75 and x < 0):
            continue
        z, h = float(land(x, y)), r.uniform(26, 46)
        if r.random() < 0.3:
            for j in range(4):
                b.cone((x, y, max(z, 0) + h * (0.10 + 0.21 * j)), h * (0.25 - 0.05 * j), h * 0.36, np.array((0.045, 0.14, 0.04)) * (0.85 + 0.12 * j), 9, pattern=21, rough=0.9)
        else:
            tree(b, x, y, max(z, 0), h, greens[r.integers(4)])
        k += 1
    f = far.rng
    for k in range(560):                                             # woods far away
        if k % 14 == 0:
            a0, q0 = f.uniform(0, 2 * math.pi), f.uniform(1050, 2700)
        a, q = a0 + f.normal() * 0.05, q0 + f.normal() * 70
        x, y, h = q * math.cos(a), q * math.sin(a), f.uniform(45, 85)
        z = float(far_land(x, y))
        if k // 14 % 3 == 0:
            far.cone((x, y, z), h * 0.32, h * 1.3, (0.04, 0.12, 0.045), 7, pattern=21, rough=0.9, shade=0.9)
        else:
            far.ball((x, y, z + h * 0.35), h * 0.52, np.array(greens[f.integers(4)]) * 0.85, 8, bumps=0.2, pattern=21, rough=0.9, shade=0.9)
    # in the sky
    fleet = [(1500, 700, 430, 100, 1, (BLUE, WHITE, SUN)), (1900, 150, 560, 95, 0, (RED, WHITE)), (1450, -650, 330, 88, 3, (TEAL, SUN, WHITE)), (300, 1700, 520, 105, 2, (SUN, RED, WHITE, BLUE)), (-600, 1500, 440, 90, 0, (ORANGE, WHITE, BLUE)),
             (-1600, 550, 420, 100, 3, (RED, SUN, WHITE)), (-1900, -200, 600, 105, 1, (ORANGE, WHITE, TEAL)), (-1450, -900, 520, 95, 2, (WHITE, BLUE, SUN, RED)), (900, -1600, 640, 110, 1, (SUN, WHITE, RED)), (-300, -1900, 760, 100, 0, (BLUE, WHITE)), (2300, 1300, 760, 90, 2, (WHITE, TEAL, ORANGE)), (1050, 1500, 330, 80, 3, (BLUE, SUN, WHITE))]
    for x, y, z, s, style, c in fleet:
        balloon(far, (x, y, z), s, c, style)
    # an airship
    m, u = np.array((-1050.0, 1150.0, 470.0)), np.array((0.80, 0.60, 0.05))
    u /= np.linalg.norm(u)
    v = np.cross((0, 0, 1.0), u)
    v /= np.linalg.norm(v)
    w, s, g = np.cross(u, v), np.linspace(-1, 1, 21), np.linspace(0, 2 * math.pi, 25)
    rad = 62 * np.sqrt(np.clip(1 - s ** 2, 0, 1)) * (1 + 0.12 * s)
    P = m + (s * 200)[:, None, None] * u + rad[:, None, None] * (np.cos(g)[None, :, None] * v + np.sin(g)[None, :, None] * w)
    skin(far, P, lambda i, j: np.where(((j % 24 < 3) | (j % 24 > 20) | ((j > 8) & (j < 15)))[..., None], np.array(WHITE), np.where((i > 13)[..., None], np.array(SUN), np.array(BLUE))), rough=0.35, coat=0.4, shade=1.0)
    for d in (v, -v, w, -w):
        far.quad([m - u * 130 + d * 40, m - u * 190 + d * 14, m - u * 215 + d * 78, m - u * 175 + d * 82], RED, rough=0.5, shade=1.0)
    far.box(m - w * 74, (70, 20, 16), WHITE, math.atan2(u[1], u[0]), bottom=True)
    # a big wheel behind the tents in the south-east
    c0, side = np.array((960.0, -900.0, 190.0)), np.array((0.68, 0.73, 0.0))
    up, tt = np.array((0, 0, 1.0)), np.linspace(0, 2 * math.pi, 25)
    for off in (-9, 9):
        o = np.array((0.73, -0.68, 0)) * off
        ring = [c0 + o + 150 * (math.cos(z) * side + math.sin(z) * up) for z in tt]
        for i in range(24):
            far.bar(ring[i], ring[i + 1], 3.2, WHITE, 5, rough=0.4, shade=1.0)
            if i % 2 == 0:
                far.bar(c0 + o, ring[i], 1.5, WHITE, 4, rough=0.4, shade=1.0)
        for e in (-1, 1):
            far.bar(c0 + o * 1.5, c0 + o * 2.2 + side * 85 * e - up * 190, 4.5, BLUE, 6, shade=1.0)
    far.ball(c0, 16, RED, 12, shade=1.0)
    for i in range(24):
        p = c0 + 150 * (math.cos(tt[i]) * side + math.sin(tt[i]) * up)
        far.ball(p - up * 12, 13, (RED, SUN, BLUE, ORANGE, TEAL, WHITE)[i % 6], 8, shade=1.0, coat=0.5)
    far.sky_ball()
    return dict(near=b.mesh(), far=far.mesh(), light=np.array(sky), pools=[])
