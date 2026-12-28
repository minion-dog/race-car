"""SNOW MOUNTAIN, what stands close around the board on the frozen lake: small winter things at the edge of the paper, then scenes with firs, animals, stalls and people, then whole houses,
a castle of ice, a ski jump, a train. Every piece stands on z = 0 around its own middle and looks to -y. Everything in cm"""
import math

import numpy as np

import place_snow as P
from build3d import Builder

WHITE, RED, BLUE, YELLOW, GREEN, TEAL = P.WHITE, P.RED, P.BLUE, P.YELLOW, P.GREEN, (0.02, 0.30, 0.34)
WOOD, PINE, DARK, IRON = P.WOOD, (0.46, 0.27, 0.11), (0.13, 0.065, 0.03), (0.035, 0.037, 0.042)
ICE, CLEAR, CREAM, STONE = (0.36, 0.62, 0.80), (0.17, 0.45, 0.69), (0.78, 0.66, 0.46), (0.33, 0.31, 0.30)
GOLD, SKIN, WARM, BULB = (0.80, 0.50, 0.10), (0.62, 0.36, 0.23), (2.9, 1.55, 0.50), (4.6, 2.5, 0.7)
SOFT, SLICK, METAL = dict(rough=0.9, pattern=24, shade=1.0), dict(rough=0.12, coat=0.8), dict(rough=0.35, metal=0.8)
FRONT, TAU = -math.pi / 2, 2 * math.pi


# ---- shapes
def new(seed):
    return Builder(120, (0.30, 0.43, 0.66), (0.34, 0.40, 0.50), seed)


def patch(b, rx, ry, h=0.6, x=0.0, y=0.0, n=30, power=3.0, wob=0.05, edge=2.6, color=WHITE, **k):
    """A flat heap of snow with a round, uneven edge: pieces stand on it, h above the ice"""
    a = np.linspace(0, TAU, n + 1)
    c, s, w = np.cos(a), np.sin(a), b.rng.uniform(0, 6, 3)
    r = (np.abs(c / rx) ** power + np.abs(s / ry) ** power) ** (-1 / power) * (1 - wob + wob * (0.5 * np.sin(3 * a + w[0]) + 0.3 * np.sin(5 * a + w[1]) + 0.2 * np.sin(9 * a + w[2])))
    rows = [(0.0 * r, h, 0.0), (np.maximum(r - edge, 0.1), h, 0.15), (r - edge * 0.45, h * 0.86, 0.7), (r - edge * 0.12, h * 0.42, 1.6), (r, 0 * h, 2.4)]
    Q = np.concatenate([np.stack([x + q * c, y + q * s, np.full(n + 1, z)], 1) for q, z, _ in rows])
    N = np.concatenate([np.stack([c * t, s * t, np.ones(n + 1)], 1) for *_, t in rows])
    g = np.arange((len(rows) - 1) * (n + 1)).reshape(len(rows) - 1, n + 1)[:, :-1].ravel()
    I = np.concatenate([np.stack([g, g + n + 1, g + n + 2], 1), np.stack([g, g + n + 2, g + 1], 1)])
    b.add(Q, N, I, color, **dict(SOFT, **k))


def blob(b, at, size, color, turn=0.0, n=10, tip=0.0, **k):
    """An egg: size = its three half lengths; tip = how much its front (x) points up"""
    lat, lon = np.linspace(-math.pi / 2, math.pi / 2, n // 2 + 1), np.linspace(0, TAU, n + 1)
    N = np.stack([np.outer(np.cos(lat), np.cos(lon)), np.outer(np.cos(lat), np.sin(lon)), np.repeat(np.sin(lat)[:, None], n + 1, 1)], 2).reshape(-1, 3)
    c, s = math.cos(tip), math.sin(tip)
    lean = lambda q: np.stack([c * q[:, 0] - s * q[:, 2], q[:, 1], s * q[:, 0] + c * q[:, 2]], 1)
    g = np.arange((n // 2) * (n + 1)).reshape(n // 2, n + 1)[:, :-1].ravel()
    b.add(b.turned(lean(N * size), at, turn), b.turned(lean(N / np.array(size)), (0, 0, 0), turn), np.concatenate([np.stack([g, g + 1, g + n + 2], 1), np.stack([g, g + n + 2, g + n + 1], 1)]), color, **k)


def tube(b, dots, r, color, n=6, ends=True, **k):
    """A bent round bar along dots; r and color: one for all or one for every dot (color: for every stretch)"""
    q = np.asarray(dots, float)
    r, t = np.broadcast_to(r, len(q)), np.gradient(q, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
    u = np.cross(t[0], (0.31, 0.17, 0.94) if abs(t[0, 2]) < 0.8 else (0.94, 0.31, 0.1))
    a, rings, dirs = np.linspace(0, TAU, n + 1), [], []
    for i in range(len(q)):
        u = u - t[i] * (u @ t[i])
        u /= np.linalg.norm(u)
        N = np.outer(np.cos(a), u) + np.outer(np.sin(a), np.cross(t[i], u))
        rings.append(q[i] + r[i] * N), dirs.append(N)
    g, many = np.arange(n), np.ndim(color) > 1
    I = np.concatenate([np.stack([g, g + 1, g + n + 2], 1), np.stack([g, g + n + 2, g + n + 1], 1)])
    if many:
        for i in range(len(q) - 1):
            b.add(np.vstack(rings[i:i + 2]), np.vstack(dirs[i:i + 2]), I, color[i % len(color)], **k)
    else:
        b.add(np.vstack(rings), np.vstack(dirs), np.concatenate([I + i * (n + 1) for i in range(len(q) - 1)]), color, **k)
    if ends:
        for i, sign in ((0, -1), (-1, 1)):
            b.add(rings[i], np.tile(t[i] * sign, (n + 1, 1)), [(0, j, j + 1) for j in range(1, n - 1)], (color[i] if many else color), **k)


def drum(b, p, q, r, color, n=10, cap=None, **k):
    """A bar with closed ends: wheels, logs, barrels that lie"""
    p, q = np.asarray(p, float), np.asarray(q, float)
    b.bar(p, q, r, color, n, **k)
    d = (q - p) / np.linalg.norm(q - p)
    u = np.cross(d, (0, 0, 1.0) if abs(d[2]) < 0.9 else (1.0, 0, 0))
    u /= np.linalg.norm(u)
    a = np.arange(n) * TAU / n
    for at, sign in ((p, -1), (q, 1)):
        b.add(at + r * (np.outer(np.cos(a), u) + np.outer(np.sin(a), np.cross(d, u))), np.tile(d * sign, (n, 1)), [(0, i, i + 1) for i in range(1, n - 1)], color if cap is None else cap, **dict(k, pattern=0))


def cut(b, dots, at, turn, thick, color, rim=None, middle=None, **k):
    """A figure cut out of a board that stands: dots = its outline [(x, z)], seen from the middle on all sides"""
    q = np.asarray(dots, float)
    m, n = q.mean(0) if middle is None else np.asarray(middle, float), len(q)
    for y, sign in ((-thick / 2, -1), (thick / 2, 1)):
        F = np.vstack([(m[0], y, m[1]), np.column_stack([q[:, 0], np.full(n, y), q[:, 1]])])
        b.add(b.turned(F, at, turn), b.turned(np.tile((0.0, sign, 0.0), (n + 1, 1)), (0, 0, 0), turn), [(0, i + 1, (i + 1) % n + 1) for i in range(n)], color, **k)
    for i in range(n):
        (x0, z0), (x1, z1) = q[i], q[(i + 1) % n]
        b.quad(b.turned(np.array([(x0, -thick / 2, z0), (x1, -thick / 2, z1), (x1, thick / 2, z1), (x0, thick / 2, z0)]), at, turn), color if rim is None else rim, **k)


def star(r, n=5, deep=0.45):
    return [(r * (1 if i % 2 == 0 else deep) * math.sin(i * math.pi / n), r * (1 if i % 2 == 0 else deep) * math.cos(i * math.pi / n)) for i in range(2 * n)]


def cap(b, x, y, z, wx, wy, h, turn=0.0):
    """Snow that lies on something flat"""
    b.box((x, y, z), (wx, wy, h * 0.55), WHITE, turn, taper=0.985, **SOFT)
    b.box((x, y, z + h * 0.55), (wx * 0.985, wy * 0.985, h * 0.45), WHITE, turn, taper=0.80, **SOFT)


def pyramid(b, at, side, h, color, turn=0.0, squash=1.0, **k):
    """A roof with four sides"""
    x, y = side / 2, side / 2 * squash
    c = b.turned(np.array([(-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0), (0, 0, h)], float), at, turn)
    for i in range(4):
        p, q, t = c[i], c[(i + 1) % 4], c[4]
        b.add([p, q, t], np.tile(np.cross(q - p, t - p), (3, 1)), [(0, 1, 2)], color[i % len(color)] if np.ndim(color) > 1 else color, **k)


def vault(b, x, y, z, long, wide, rise, thick, color, turn=0.0, n=8, **k):
    """A bent roof along x"""
    a = np.linspace(math.pi, 0, n + 1)
    low = np.column_stack([wide / 2 * np.cos(a), rise * np.sin(a)])
    P.Spot(b, x, y, z, turn).slab(low, low * (1.03, 1) + (0, thick) * np.array([1])[:, None], -long / 2, long / 2, color, **k)


def spot(b, x=0.0, y=0.0, z=0.0, turn=0.0):
    """Own directions: u to the front (-y), v to the right (+x), z up"""
    return P.Spot(b, x, y, z, FRONT + turn)


def tree(b, x, y, z, h, wide=0.27, layers=5, n=10, snow=1.0, green=0.5):
    """A fir under snow; gives back [(radius of the points, height)] of its skirts"""
    r, a0, out = b.rng, b.rng.uniform(0, 6), []
    Q, C, I, N, m = [], [], [], [], 0
    rows = ((0.05, 1.0, 1.0), (0.58, 0.42, 0.88), (1.0, 0.0, 0.28), (0.45, 0.10, 0.0))
    for k in range(layers):
        t = k / (layers - 1 + 0.35)
        lo, tall, R = h * (0.10 + 0.78 * t), h * (0.30 - 0.12 * t) * 5 / layers * 1.05, h * wide * (1 - 0.86 * t)
        a, jag = a0 + k * 1.3 + np.arange(n + 1) * TAU / n, np.r_[r.uniform(0.84, 1.12, n), 0]
        jag[-1] = jag[0]
        out.append((R, z + lo))
        for f, up, white in rows:
            q, c, s = R * f * (1 + (jag - 1) * f), np.cos(a), np.sin(a)
            Q.append(np.stack([x + q * c, y + q * s, z + lo + tall * up - (jag - 0.97) * f * R * 0.55], 1))
            N.append(np.stack([c, s, np.full(n + 1, 0.55 if white > 0 else -0.8)], 1))
            C.append(np.stack([np.full(n + 1, white * snow), np.full(n + 1, green), np.zeros(n + 1)], 1))
        for j in range(3):
            g = m + j * (n + 1) + np.arange(n)
            I += [np.stack([g, g + 1, g + n + 2], 1), np.stack([g, g + n + 2, g + n + 1], 1)]
        m += 4 * (n + 1)
    Q = np.concatenate(Q)
    b.add(Q, np.concatenate(N), np.concatenate(I), np.concatenate(C), rough=0.9, pattern=35, id=0, shade=0.5 + 0.5 * np.clip((Q[:, 2] - z) / h * 1.6, 0, 1))
    b.lathe((x, y, z - 0.3), [(h * 0.034, 0), (h * 0.024, h * 0.2)], (0.10, 0.06, 0.035), 6, rough=0.9)
    return out


# ---- figures
def person(b, x, y, z, look, coat, hat, h=5.0, pose="stand", pants=(0.03, 0.035, 0.06), n=7):
    """Somebody in winter clothes. pose: stand, wave, skate, sit, hold, up (both arms)"""
    d, q = np.array((math.cos(look), math.sin(look), 0)), np.array((-math.sin(look), math.cos(look), 0))
    low = -0.24 if pose == "sit" else 0.0
    o = np.array((x, y, z), float)
    at = lambda f, s, u: o + h * (f * d + s * q + np.array((0, 0, u + low)))
    if pose == "sit":
        for s in (-0.08, 0.08):
            tube(b, [at(0.0, s, 0.40), at(0.27, s, 0.40), at(0.30, s, 0.24)], 0.062 * h, pants, 5)
    elif pose == "skate":
        tube(b, [at(0.0, -0.05, 0.44), at(0.09, -0.06, 0.22), at(0.02, -0.06, 0.03)], 0.062 * h, pants, 5)
        tube(b, [at(0.0, 0.05, 0.44), at(-0.12, 0.09, 0.26), at(-0.34, 0.14, 0.17)], 0.060 * h, pants, 5)
        b.bar(at(-0.10, -0.06, 0.015), at(0.13, -0.06, 0.015), 0.016 * h, (0.6, 0.6, 0.62), 4)
    else:
        for s in (-0.075, 0.075):
            b.bar(at(0.02, s, 0.0), at(0, s, 0.44), 0.068 * h, pants, 5)
            blob(b, at(0.05, s, 0.03), (0.10 * h, 0.06 * h, 0.05 * h), IRON, look, 4)
    b.lathe(at(0, 0, 0.36), [(0.145 * h, 0), (0.165 * h, 0.05 * h), (0.155 * h, 0.25 * h), (0.10 * h, 0.42 * h), (0.02 * h, 0.46 * h)], coat, n, rough=0.85, squash=1.0)
    hands = dict(stand=((0.05, -0.21, 0.42), (0.05, 0.21, 0.42)), sit=((0.18, -0.15, 0.46), (0.18, 0.15, 0.46)), wave=((0.05, -0.21, 0.42), (0.06, 0.27, 0.98)), skate=((0.12, -0.33, 0.58), (-0.12, 0.33, 0.62)), hold=((0.24, -0.09, 0.60), (0.24, 0.09, 0.60)), up=((0.06, -0.24, 1.02), (0.06, 0.24, 1.02)))[pose]
    for s, p in zip((-0.125, 0.125), hands):
        b.bar(at(0, s, 0.72), at(*p), 0.05 * h, coat, 5, rough=0.85)
        b.ball(at(*p), 0.055 * h, hat, 5 if n > 6 else 4)
    b.ball(at(0.015, 0, 0.90), 0.098 * h, SKIN, 8 if n > 6 else 6, rough=0.8)
    b.lathe(at(0, 0, 0.775), [(0.10 * h, 0), (0.125 * h, 0.03 * h), (0.09 * h, 0.065 * h)], hat, n, rough=0.95)
    b.lathe(at(-0.01, 0, 0.92), [(0.112 * h, 0), (0.112 * h, 0.035 * h), (0.075 * h, 0.105 * h), (0, 0.13 * h)], hat, n, rough=0.95)
    b.ball(at(-0.01, 0, 1.06), 0.038 * h, WHITE, 5 if n > 6 else 4)
    return at


def deer(b, x, y, z, look, h=7.0, horns=True, coat=(0.30, 0.155, 0.065), down=False, harness=None):
    """A reindeer; h = the height of its back"""
    s = P.Spot(b, x, y, z, look)
    for u, v in ((-0.42, -0.14), (-0.42, 0.14), (0.38, -0.14), (0.38, 0.14)):
        tube(b, [s(u * h, v * h, 0.62 * h), s((u - 0.03) * h, v * h, 0.32 * h), s(u * h, v * h, 0)], [0.10 * h, 0.05 * h, 0.045 * h], np.array(coat) * 0.6, 5, False, rough=0.9)
    blob(b, s(-0.02 * h, 0, 0.76 * h), (0.60 * h, 0.245 * h, 0.27 * h), coat, look, 10, rough=0.9)
    blob(b, s(-0.58 * h, 0, 0.88 * h), (0.10 * h, 0.07 * h, 0.08 * h), WHITE, look, 6, rough=0.9)
    head = s(0.86 * h, 0, 0.30 * h) if down else s(0.80 * h, 0, 1.32 * h)
    tube(b, [s(0.40 * h, 0, 0.82 * h), s(0.62 * h, 0, (0.62 if down else 1.06) * h), head], [0.20 * h, 0.15 * h, 0.10 * h], (0.62, 0.52, 0.40), 7, False, rough=0.9)
    blob(b, head + s(0.10 * h, 0, 0) - s(0, 0, 0), (0.20 * h, 0.095 * h, 0.105 * h), coat, look, 8, -0.35, rough=0.9)
    b.ball(head + (s(0.28 * h, 0, -0.07 * h) - s(0, 0, 0)), 0.045 * h, (0.02, 0.015, 0.015), 6)
    for v in (-1, 1):
        if horns:
            e = lambda u, w, up: head + (s(u * h, v * w * h, up * h) - s(0, 0, 0))
            tube(b, [e(0, 0.05, 0.08), e(-0.16, 0.16, 0.32), e(-0.10, 0.27, 0.58), e(0.06, 0.24, 0.80)], [0.030 * h, 0.028 * h, 0.022 * h, 0.012 * h], (0.52, 0.38, 0.22), 4)
            for p, q in (((-0.12, 0.13, 0.26), (0.08, 0.15, 0.40)), ((-0.13, 0.23, 0.48), (-0.28, 0.25, 0.66))):
                b.bar(e(*p), e(*q), 0.017 * h, (0.52, 0.38, 0.22), 4)
        b.bar(head + (s(-0.04 * h, v * 0.08 * h, 0.05 * h) - s(0, 0, 0)), head + (s(-0.10 * h, v * 0.22 * h, 0.09 * h) - s(0, 0, 0)), 0.032 * h, coat, 4)
    if harness:
        tube(b, [s(0.22 * h, 0.28 * h * math.cos(a), 0.76 * h + 0.30 * h * math.sin(a)) for a in np.linspace(0, TAU, 9)], 0.035 * h, harness, 4, False)
    return s


def snowman(b, x, y, h, scarf, hat, look, z=0.4):
    """Three balls with a carrot, coal, a scarf and a high hat or a woollen one"""
    d, q = np.array((math.cos(look), math.sin(look), 0)), np.array((-math.sin(look), math.cos(look), 0))
    at = lambda f, s, up: np.array((x, y, z)) + h * (f * d + s * q + np.array((0, 0, up)))
    for up, r, n in ((0.21, 0.25, 12), (0.53, 0.185, 10), (0.78, 0.135, 8)):
        b.ball(at(0, 0, up), r * h, WHITE, n, bumps=0.02, **SOFT)
    tube(b, [at(0.11, 0, 0.785), at(0.21, 0, 0.78), at(0.31, 0, 0.765)], [0.026 * h, 0.018 * h, 0.002], (0.90, 0.28, 0.02), 6, False)
    for s, up, f in ((-0.05, 0.825, 0.120), (0.05, 0.825, 0.120), (-0.05, 0.735, 0.118), (-0.02, 0.722, 0.124), (0.02, 0.722, 0.124), (0.05, 0.735, 0.118), (0, 0.47, 0.172), (0, 0.55, 0.183), (0, 0.62, 0.162)):
        b.ball(at(f, s, up), (0.02 if up != 0.735 and up != 0.722 else 0.013) * h, IRON, 4)
    b.lathe(at(0, 0, 0.655), [(0.13 * h, 0), (0.155 * h, 0.025 * h), (0.125 * h, 0.055 * h)], scarf, 11, rough=0.9)
    b.quad([at(0.13, 0.05, 0.68), at(0.13, 0.11, 0.68), at(0.22, 0.13, 0.44), at(0.22, 0.06, 0.44)], scarf, rough=0.9)
    for k in (-1, 1):
        a, e = at(0, k * 0.15, 0.56), at(0.08, k * 0.42, 0.70 if k > 0 else 0.60)
        b.bar(a, e, 0.012 * h, DARK, 4), b.bar(a + (e - a) * 0.75, e + (0, 0, 0.07 * h), 0.008 * h, DARK, 4)
    if hat:
        b.cylinder(at(0, 0, 0.88), 0.16 * h, 0.02 * h, (0.02, 0.02, 0.025), 11), b.cylinder(at(0, 0, 0.90), 0.10 * h, 0.17 * h, (0.02, 0.02, 0.025), 11), b.lathe(at(0, 0, 0.90), [(0.104 * h, 0), (0.104 * h, 0.04 * h)], scarf, 11)
    else:
        b.lathe(at(0, 0, 0.84), [(0.136 * h, 0), (0.138 * h, 0.045 * h), (0.115 * h, 0.10 * h), (0.05 * h, 0.155 * h), (0, 0.165 * h)], scarf, 11, rough=0.95), b.lathe(at(0, 0, 0.835), [(0.145 * h, 0), (0.15 * h, 0.025 * h), (0.14 * h, 0.05 * h)], WHITE, 11), b.ball(at(0, 0, 1.02), 0.045 * h, WHITE, 6)


# ---- things
def bench(b, x, y, z, turn, long=9.0, wood=PINE, snow=False):
    s = spot(b, x, y, z, turn)
    for u in (-0.9, 0.5):
        s.box((u, 0, 1.7), (1.2, long, 0.4), wood, bottom=True)
    for up in (2.9, 4.0):
        s.box((-1.9, 0, up), (0.35, long, 0.8), wood, bottom=True)
    for v in (-long * 0.4, long * 0.4):
        s.box((-0.2, v, 0), (2.8, 0.5, 1.7), IRON), s.bar((-1.6, v, 1.5), (-2.1, v, 4.8), 0.22, IRON, 4)
    if snow:
        s.box((-0.2, long * 0.12, 2.1), (2.6, long * 0.7, 0.7), WHITE, taper=0.85, **SOFT)


def lantern(b, x, y, z, h, arm=0.0, color=IRON):
    """A lamp post with a light like a little house; arm = how far the lamp hangs to the side"""
    b.lathe((x, y, z), [(0.9, 0), (0.75, 0.9), (0.30, 1.4), (0.24, h - 3.2)], color, 7, rough=0.5)
    top = h - 3.0
    if arm:
        tube(b, [(x, y, z + top - 0.4), (x + arm * 0.1, y, z + top + 1.6), (x + arm * 0.6, y, z + top + 2.2), (x + arm, y, z + top + 1.2)], 0.2, color, 5)
        top -= 1.7
    p = (x + arm, y, z + top)
    b.lathe(p, [(0.62, 0), (1.05, 2.0)], BULB, 6, pattern=255)
    b.lathe((p[0], p[1], p[2] + 2.0), [(1.45, 0), (0.5, 0.9), (0.15, 1.3)], color, 6, smooth=False)
    b.lathe((p[0], p[1], p[2] + 2.25), [(1.35, 0), (0.95, 0.65), (0, 1.0)], WHITE, 6, **SOFT)
    return p


def string(b, p, q, sag, n, color=BULB, r=0.42, flags=None):
    """A string of warm lamps from p to q, or of small flags (pointed and square in turn)"""
    p, q = np.asarray(p, float), np.asarray(q, float)
    way = [p + (q - p) * t - (0, 0, 4 * sag * t * (1 - t)) for t in np.linspace(0, 1, n + 1)]
    tube(b, way, 0.09, IRON, 3, False)
    for i, (u, w) in enumerate(zip(way, way[1:])):
        if flags:
            e, m = (w - u) * 0.74, u + (w - u) * 0.13
            down = np.array((0, 0, np.linalg.norm(w - u) * 0.8))
            if i % 2:
                b.add([m, m + e, m + e / 2 - down], np.tile(np.cross(e, down), (3, 1)), [(0, 1, 2)], flags[i % len(flags)], rough=0.8, shade=1.0)
            else:
                b.quad([m, m + e, m + e - down * 0.75, m - down * 0.75], flags[i % len(flags)], rough=0.8, shade=1.0)
        elif i:
            b.ball(u - (0, 0, r), r, color, 4, pattern=255)


def present(b, x, y, z, w, h, color, band, turn=0.0, d=None, bow=True):
    d = w if d is None else d
    b.box((x, y, z), (w, d, h), color, turn, rough=0.45)
    b.box((x, y, z), (w * 0.2, d * 1.02, h * 1.015), band, turn, rough=0.35)
    b.box((x, y, z), (w * 1.02, d * 0.2, h * 1.015), band, turn, rough=0.35)
    if bow:
        for s in (-1, 1):
            blob(b, b.turned(np.array([(s * w * 0.17, 0, h * 1.1)]), (x, y, z), turn)[0], (w * 0.19, w * 0.09, w * 0.11), band, turn, 6, s * 0.4, rough=0.35)


def cane(b, x, y, z, h, lean=0.0, turn=0.0, r=0.42, n=6):
    """A stick of sugar with stripes"""
    k = h * 0.17
    way = [(0, 0, t) for t in np.linspace(0, h - k, 8)] + [(k - k * math.cos(a), 0, h - k + k * math.sin(a)) for a in np.linspace(0.45, 3.3, 7)]
    q = np.array(way) + np.array([(lean * p[2], 0, 0) for p in way])
    tube(b, b.turned(q, (x, y, z), turn), r, [RED, (0.80, 0.78, 0.74)], n, rough=0.25, coat=0.6)


def skis(b, x, y, z, h, color, turn=0.0, lean=0.12, stripe=(0.80, 0.78, 0.74)):
    """A pair of skis that lean back, with bent tips"""
    s = spot(b, x, y, z, turn)
    for v in (-0.65, 0.65):
        way = [(0, 0), (-lean * h * 0.5, h * 0.5), (-lean * h * 0.93, h * 0.93), (-lean * h * 0.93 + 0.55, h)]
        for i, (p, q) in enumerate(zip(way, way[1:])):
            w = 0.5 if i < 2 else 0.3
            for o in (0, 0.18):
                s.face([(p[0] + o, v - 0.5, p[1]), (p[0] + o, v + 0.5, p[1]), (q[0] + o, v + w, q[1]), (q[0] + o, v - w, q[1])], stripe if i == 1 and o else color, rough=0.3, coat=0.7)


def sledge(b, x, y, z, turn, long=8.0, color=RED, wood=PINE):
    s = P.Spot(b, x, y, z, turn)
    w, h = long * 0.17, long * 0.20
    for v in (-w, w):
        tube(b, [s(-long * 0.5, v, 0.2), s(long * 0.32, v, 0.2), s(long * 0.46, v, h * 0.45), s(long * 0.5, v, h * 1.1), s(long * 0.42, v, h * 1.45)], long * 0.022, color, 5)
        for u in (-0.32, 0.2):
            s.bar((u * long, v, 0.2), (u * long, v, h), long * 0.02, color, 4)
    for v in (-1, 0, 1):
        s.box((-long * 0.05, v * w * 0.86, h), (long * 0.86, w * 0.7, long * 0.035), wood, bottom=True, rough=0.7)
    s.bar((long * 0.42, -w, h * 1.45), (long * 0.42, w, h * 1.45), long * 0.022, color, 5)
    return s


def fence(b, p, q, n, h=3.0, wood=WOOD[2], snow=True):
    """Posts with two rails and snow on the upper one"""
    p, q = np.asarray(p, float), np.asarray(q, float)
    turn = math.atan2(q[1] - p[1], q[0] - p[0])
    for t in np.linspace(0, 1, n):
        b.box(tuple(p + (q - p) * t), (0.75, 0.75, h * 1.12), wood, turn)
    long, m = float(np.linalg.norm(q - p)), (p + q) / 2
    for f in (0.42, 0.86):
        b.box((m[0], m[1], m[2] + h * f), (long, 0.35, h * 0.16), wood, turn, bottom=True)
    if snow:
        b.box((m[0], m[1], m[2] + h * 1.02), (long + 1, 0.95, 0.5), WHITE, turn, taper=0.97, **SOFT)


# ---- row 0: small things at the edge of the paper
def snowballs(b):
    patch(b, 5.2, 4.4, 0.4, n=20, edge=1.4)
    for a in (0.5, 2.6, 4.7):
        b.ball((1.95 * math.cos(a), 1.95 * math.sin(a), 1.95), 1.72, WHITE, 12, bumps=0.02, **SOFT)
    b.ball((0, 0, 4.55), 1.7, WHITE, 12, bumps=0.02, **SOFT)
    b.ball((3.9, -2.2, 1.0), 0.95, WHITE, 8, **SOFT)


def storm_lantern(b):
    patch(b, 4.0, 3.6, 0.35, n=20, edge=1.2)
    b.box((0, 0, 0.3), (4.4, 4.4, 0.7), RED, rough=0.35, coat=0.6), b.box((0, 0, 1.0), (3.8, 3.8, 0.4), RED, rough=0.35)
    b.cylinder((0, 0, 1.4), 0.75, 1.9, (0.80, 0.74, 0.60), 10), b.lathe((0, 0, 3.3), [(0.05, 0), (0.42, 0.4), (0.30, 0.9), (0, 1.5)], (6.0, 3.2, 0.9), 7, pattern=255)
    for x in (-1.75, 1.75):
        for y in (-1.75, 1.75):
            b.box((x, y, 1.2), (0.42, 0.42, 4.5), RED, rough=0.35)
    for x, y, wx, wy in ((0, -1.75, 3.5, 0.22), (0, 1.75, 3.5, 0.22), (-1.75, 0, 0.22, 3.5), (1.75, 0, 0.22, 3.5)):
        b.box((x, y, 3.3), (wx, wy, 0.22), RED, bottom=True)
    b.box((0, 0, 5.6), (4.6, 4.6, 0.45), RED, bottom=True, rough=0.35)
    pyramid(b, (0, 0, 6.0), 4.6, 1.9, RED, rough=0.35), pyramid(b, (0, 0, 6.35), 4.2, 1.75, WHITE, **SOFT)
    tube(b, [(1.05 * math.cos(a), 0, 8.0 + 0.95 * math.sin(a)) for a in np.linspace(-0.6, 3.75, 12)], 0.13, IRON, 5, **METAL)


def loft(b, rows, at, turn, color, n=12, power=2.3, **k):
    """A skin over flat eggs that lie on each other: rows = [(height, back end, front end, half of its width), ...] from the bottom to the top"""
    a = np.linspace(0, TAU, n + 1)
    c, s = [np.sign(q) * np.abs(q) ** (2 / power) for q in (np.cos(a), np.sin(a))]
    Q = np.array([np.column_stack([(x0 + x1) / 2 + (x1 - x0) / 2 * c, w * s, np.full(n + 1, z)]) for z, x0, x1, w in rows], float)
    round_ = np.roll(Q[:, :-1], -1, 1) - np.roll(Q[:, :-1], 1, 1)
    N = np.cross(np.concatenate([round_, round_[:, :1]], 1), np.gradient(Q, axis=0)).reshape(-1, 3)
    g = np.arange((len(rows) - 1) * (n + 1)).reshape(len(rows) - 1, n + 1)[:, :-1].ravel()
    b.add(b.turned(Q.reshape(-1, 3), at, turn), b.turned(N, (0, 0, 0), turn), np.concatenate([np.stack([g, g + 1, g + n + 2], 1), np.stack([g, g + n + 2, g + n + 1], 1)]), color, **k)


def skates(b):
    """A pair of ice skates, heel to heel: they stand on the bare ice on their long blades"""
    boot = [(1.7, -2.6, 2.85, 1.12), (2.1, -2.75, 3.1, 1.28), (2.65, -2.75, 3.0, 1.28), (3.1, -2.62, 2.5, 1.2), (3.45, -2.48, 1.6, 1.12), (3.9, -2.34, 0.85, 1.05), (4.7, -2.22, 0.45, 1.02), (6.6, -2.45, 0.55, 1.2)]
    blade = [(-3.2, 0.15), (-3.0, 0.0), (2.5, 0.0), (3.15, 0.14), (3.6, 0.5), (3.7, 1.0), (3.4, 1.05), (3.05, 0.78), (2.6, 0.72), (-3.0, 0.72), (-3.2, 0.55)]
    zs, front = [r[0] for r in boot], [r[2] for r in boot]
    for x, y, turn in ((2.5, -0.5, -0.55), (-2.4, 0.5, math.pi + 0.40)):
        s, at = P.Spot(b, x, y, 0.0, turn), (x, y, 0.0)
        cut(b, blade, at, turn, 0.32, (0.27, 0.30, 0.35), middle=(0.0, 0.36), **METAL)
        for u in (-1.7, 1.7):
            s.box((u, 0, 0.6), (1.5, 0.6, 0.95), IRON, taper=0.8)
        loft(b, [(1.4, -2.7, 2.9, 1.15), (1.78, -2.75, 3.05, 1.24)], at, turn, IRON)
        loft(b, boot, at, turn, (0.80, 0.80, 0.78), rough=0.4, coat=0.3)
        loft(b, [(6.3, -2.55, 0.65, 1.28), (6.6, -2.85, 0.95, 1.55), (7.2, -2.85, 0.95, 1.55), (7.45, -2.5, 0.6, 1.2), (7.0, -1.0, -0.9, 0.05)], at, turn, RED, rough=0.95)
        for z in (3.5, 4.3, 5.1):                                                                   # crossed laces and a bow
            for e in (-1, 1):
                s.bar((np.interp(z, zs, front) + 0.10, -0.55 * e, z), (np.interp(z + 0.7, zs, front) + 0.10, 0.55 * e, z + 0.7), 0.13, RED, 3)
        for e in (-1, 1):
            tube(b, [s(0.65, 0, 5.95), s(0.95, 0.75 * e, 6.25), s(1.0, 1.15 * e, 5.9), s(0.9, 0.7 * e, 5.6), s(0.65, 0, 5.95)], 0.15, RED, 3, False)


def presents(b):
    patch(b, 6.0, 4.6, 0.35, n=20, edge=1.4)
    present(b, -1.6, 0.6, 0.35, 4.8, 3.9, RED, (0.82, 0.78, 0.66), 0.25), present(b, 2.9, -0.7, 0.35, 3.3, 2.5, BLUE, GOLD, -0.35, 2.9)
    present(b, -1.4, 0.7, 4.3, 2.7, 1.9, (0.80, 0.78, 0.70), GREEN, -0.3)
    cane(b, 4.6, 1.9, 0.2, 5.6, -0.12, 0.6, 0.30, 5)


def hockey(b):
    patch(b, 5.4, 3.8, 0.5, n=20, edge=1.6), b.ball((0, 0.8, 0.2), 2.5, WHITE, 12, squash=0.75, bumps=0.06, **SOFT)
    for k, c in ((-1, BLUE), (1, RED)):
        y = 0.8 - 0.35 * k
        p, q = np.array((k * 2.9, y, 7.6)), np.array((-k * 2.6, y, 1.2))
        b.box((0, 0, 0), (0.01, 0.01, 0.01), WHITE)
        tube(b, [p, p + (q - p) * 0.22, p + (q - p) * 0.24, p + (q - p) * 0.72, p + (q - p) * 0.74, q], 0.36, [IRON, c, PINE, c, PINE], 6, rough=0.5)
        cut(b, [(-0.3, -0.5), (-k * 3.0, -0.6), (-k * 3.1, 0.7), (-k * 0.2, 0.75)], tuple(q), 0.0, 0.42, IRON)
    for x, y, z in ((0.2, -2.3, 0.4), (3.6, -1.6, 0.4), (0.6, -2.0, 1.15)):
        b.cylinder((x, y, z), 1.15, 0.72, (0.012, 0.012, 0.014), 14, rough=0.5)


def ice_blocks(b):
    patch(b, 5.8, 4.8, 0.3, n=20, edge=1.4)
    for x, y, z, w, d, h, t in ((-1.9, 0.3, 0.2, 4.2, 4.0, 3.2, 0.2), (2.5, -0.6, 0.2, 3.7, 3.6, 2.9, -0.3), (-0.4, 0.4, 3.35, 3.8, 3.6, 3.0, 0.62)):
        b.box((x, y, z), (w, d, h), (0.16, 0.46, 0.68), t, top=(0.62, 0.78, 0.88), taper=0.97, rough=0.05, coat=1.0)
        s, k = spot(b, x, y, z, t), 1 if x < -1 else -1 if x > 0 else 0.7
        for u in (-d / 2 - 0.02, d / 2 + 0.02):                                                    # white cracks
            for p, q_ in (((-0.40, 0.95), (-0.05, 0.45)), ((-0.05, 0.45), (0.30, 0.62)), ((-0.05, 0.45), (0.08, 0.08))):
                s.bar((u * 0.99, p[0] * w * k, p[1] * h), (u * 0.99, q_[0] * w * k, q_[1] * h), 0.05, WHITE, 3)
    b.ball((-0.4, 0.4, 6.35), 1.65, WHITE, 12, squash=0.35, **SOFT), b.ball((3.2, -0.5, 3.0), 1.4, WHITE, 10, squash=0.35, **SOFT)
    for x, y in ((3.9, -3.0), (-3.4, -2.8), (0.6, -3.0)):
        b.box((x, y, 0.2), (0.9, 0.8, 0.8), ICE, x, taper=0.7, rough=0.08, coat=1.0)


def potted_fir(b):
    patch(b, 3.8, 3.4, 0.35, n=18, edge=1.2)
    b.cylinder((0, 0, 0.3), 1.25, 1.9, (0.50, 0.17, 0.07), 12, r2=1.65), b.lathe((0, 0, 1.9), [(1.7, 0), (1.85, 0.1), (1.85, 0.45), (1.6, 0.55), (0, 0.5)], (0.50, 0.17, 0.07), 12)
    skirts = tree(b, 0, 0, 1.7, 6.6, 0.36, 4, 10, 0.72)
    for i, (r, z) in enumerate(skirts[:3]):
        for j in range(3 - (i == 2)):
            a = j * TAU / 3 + i * 1.1 + 0.4
            b.ball((r * 0.86 * math.cos(a), r * 0.86 * math.sin(a), z - 0.05), 0.36, (RED, GOLD, BLUE)[(i + j) % 3], 6, rough=0.12, coat=1.0)
    cut(b, star(0.95), (0, 0, 8.35), 0.0, 0.3, (3.2, 1.9, 0.4), pattern=255)


def shovel(b):
    patch(b, 5.6, 4.2, 0.4, n=20, edge=1.4), b.ball((0.4, 0.8, 0.3), 3.4, WHITE, 12, squash=0.62, bumps=0.07, **SOFT), b.ball((3.0, -0.6, 0.3), 1.8, WHITE, 10, squash=0.6, bumps=0.06, **SOFT)
    p, q = np.array((-1.6, -1.2, 3.1)), np.array((0.9, 0.6, 6.9))
    b.bar(p, q, 0.30, PINE, 7)
    d, side = (q - p) / np.linalg.norm(q - p), np.array((0.58, -0.81, 0))
    tube(b, [q, q + side * 0.95 + d * 0.5, q + side * 0.95 + d * 1.2, q - side * 0.95 + d * 1.2, q - side * 0.95 + d * 0.5, q], 0.2, IRON, 5)
    up = np.cross(side, d)
    for o in (0, 0.22):
        a = [p - d * t + side * w * 2.0 + up * (0.45 * abs(w) + o) for t, w in ((-0.2, -0.75), (-0.2, 0), (-0.2, 0.75), (3.0, 1), (3.3, 0), (3.0, -1))]
        b.add(a, np.tile(up, (6, 1)), [(0, 1, 4), (0, 4, 5), (1, 2, 3), (1, 3, 4)], BLUE, rough=0.3, coat=0.7)


def cocoa(b):
    patch(b, 4.6, 4.0, 0.3, n=20, edge=1.2)
    b.lathe((0, 0, 0.3), [(1.7, 0), (2.15, 0.25), (2.25, 1.2), (2.25, 4.2), (2.35, 4.75), (2.12, 4.75), (2.05, 4.2)], RED, 18, rough=0.18, coat=1.0)
    b.lathe((0, 0, 4.55), [(2.1, 0), (0, 0.01)], (0.16, 0.06, 0.022), 16, rough=0.2)
    tube(b, [(2.1 + 1.5 * math.cos(a), 0, 2.7 + 1.35 * math.sin(a)) for a in np.linspace(-1.5, 1.5, 9)], 0.33, RED, 6, False, rough=0.18, coat=1.0)
    for x, y, t in ((-0.7, 0.3, 0.3), (0.6, 0.7, 1.0), (0.2, -0.8, 0.1)):
        b.box((x, y, 4.45), (1.05, 1.05, 0.85), (0.82, 0.78, 0.72), t, taper=0.9)
    for y, turn in ((-2.28, 0.0), (2.28, 0.0)):
        for a in (0, math.pi / 3, 2 * math.pi / 3):
            dx, dz = 1.15 * math.cos(a), 1.15 * math.sin(a)
            b.bar((-dx, y * (1 - 0.07 * abs(dx)), 2.8 - dz), (dx, y * (1 - 0.07 * abs(dx)), 2.8 + dz), 0.14, (0.82, 0.80, 0.76), 4)
    cane(b, -0.9, 0.9, 3.4, 4.6, -0.18, 0.3, 0.27, 5)


def little_sledge(b):
    patch(b, 6.0, 3.4, 0.3, n=20, edge=1.4)
    s = sledge(b, 0, 0, 0.3, 0.12, 10.0, IRON, (0.58, 0.32, 0.11))
    s.box((-0.4, 0, 2.35), (4.4, 3.3, 0.5), RED, taper=0.94, rough=0.95), s.box((-0.4, 0, 2.6), (1.0, 3.35, 0.32), (0.80, 0.78, 0.70), taper=0.96, rough=0.95)
    tube(b, [s(4.2, -1.6, 2.9), s(4.9, -1.9, 1.2), s(4.2, -2.6, 0.45), s(2.4, -2.7, 0.4), s(1.0, -2.4, 0.4)], 0.13, (0.55, 0.42, 0.24), 4)


def small_snowman(b):
    patch(b, 4.0, 3.6, 0.35, n=18, edge=1.2)
    for z, r, n in ((2.0, 1.95, 13), (4.7, 1.45, 10), (6.75, 1.1, 10)):
        b.ball((0, 0, z), r, WHITE, n, bumps=0.02, **SOFT)
    b.lathe((0, 0, 5.45), [(1.0, 0), (1.28, 0.2), (1.0, 0.5)], GREEN, 12, rough=0.95), b.box((0.7, -1.3, 3.8), (0.62, 0.25, 1.8), GREEN, 0.2)
    b.bar((0, -0.95, 6.75), (0.1, -2.3, 6.6), 0.17, (0.90, 0.28, 0.02), 6)
    for p in ((-0.4, -1.0, 7.1), (0.4, -1.0, 7.1), (0, -1.42, 4.9), (0, -1.45, 4.3)):
        b.ball(p, 0.17, IRON, 6)
    b.lathe((0, 0, 7.45), [(1.05, 0), (1.15, 0.12), (0.72, 0.2), (0.72, 0.9), (0.95, 0.95), (0.3, 1.3), (0, 1.3)], (0.60, 0.33, 0.09), 12, smooth=False, rough=0.8)
    for s in (-1, 1):
        tube(b, [(s * 1.2, 0, 4.9), (s * 2.5, -0.2, 5.6), (s * 3.2, -0.3, 6.6)], [0.12, 0.10, 0.06], DARK, 4), b.bar((s * 2.5, -0.2, 5.6), (s * 3.4, -0.4, 5.7), 0.07, DARK, 4)


def cones(b):
    patch(b, 5.4, 3.8, 0.3, n=20, edge=1.4)
    for x, y, t, h in ((-1.9, 0.2, 0, 3.6), (2.3, 0.5, 1, 3.1)):
        z = np.linspace(0, 1, 13)
        r = np.interp(z, (0, 0.18, 0.4, 1), (0.6, 1.35, 1.35, 0.12)) * np.where(np.arange(13) % 2, 1.08, 0.66)
        b.lathe((x, y, 0.3), np.column_stack([r * h / 3.4, z * h]), (0.23, 0.105, 0.042), 9, turn=t, rough=0.85)
        b.ball((x, y, 0.3 + h * 0.98), 0.45, WHITE, 6, squash=0.6, **SOFT)
    for i in range(7):                                                                              # a branch of a fir with red berries
        a, x = 0.5 + 0.12 * i, -3.6 + i * 1.15
        for s in (-1, 1):
            b.quad([(x, -2.2, 0.75), (x + 0.4, -2.2, 0.8), (x + 1.7, -2.2 + s * 1.3, 0.6), (x + 1.2, -2.2 + s * 1.5, 0.55)], (0.03, 0.15, 0.05), rough=0.8)
    b.bar((-4.2, -2.2, 0.6), (4.4, -2.2, 0.75), 0.14, DARK, 4)
    for x, y in ((-0.6, -2.0), (0.1, -2.5), (0.5, -1.8)):
        b.ball((x, y, 1.05), 0.42, RED, 8, rough=0.2, coat=0.8)


def firewood(b):
    patch(b, 5.6, 4.2, 0.35, n=20, edge=1.4)
    for i in range(3):
        for j in range(3 - i):
            x, z = (j - (2 - i) / 2) * 2.45, 1.45 + 2.1 * i
            drum(b, (x, -2.8 + 0.3 * ((i + j) % 2), z), (x, 2.7, z), 1.2, WOOD[(i + j) % 3], 10, (0.62, 0.42, 0.21), rough=0.9, pattern=3)
            b.bar((x, -2.86 + 0.3 * ((i + j) % 2), z), (x, -2.83 + 0.3 * ((i + j) % 2), z), 0.7, (0.40, 0.23, 0.10), 10)
            b.add([(x + 0.72 * math.cos(a), -2.84 + 0.3 * ((i + j) % 2), z + 0.72 * math.sin(a)) for a in np.arange(9) * TAU / 9], np.tile((0, -1.0, 0), (9, 1)), [(0, e, e + 1) for e in range(1, 8)], (0.44, 0.25, 0.10))
    blob(b, (0, 0.1, 6.6), (1.15, 2.9, 0.62), WHITE, 0, 10, **SOFT)
    for s in (-1, 1):
        blob(b, (s * 1.95, 0.2, 4.45), (0.75, 2.7, 0.5), WHITE, 0, 8, **SOFT)
    p, q = np.array((3.9, -2.2, 0.8)), np.array((4.7, -0.9, 5.6))                                 # an axe that leans at the wood
    b.bar(p, q, 0.25, PINE, 6), b.box(tuple(q - (0.35, 0.3, 1.5)), (2.5, 0.45, 1.3), RED, 0.4, bottom=True, rough=0.4)


def hare(b):
    patch(b, 4.4, 3.4, 0.35, n=20, edge=1.3)
    c, w = (0.36, 0.23, 0.13), (0.74, 0.68, 0.58)
    blob(b, (0, 0.5, 2.0), (2.1, 1.35, 1.6), c, 0.25, 11, 0.35, rough=0.95), blob(b, (-1.1, 0.5, 1.4), (1.35, 1.5, 1.15), c, 0.25, 8, rough=0.95)
    b.ball((-2.5, -0.1, 1.5), 0.62, w, 8), blob(b, (1.7, 0.7, 3.7), (1.15, 0.85, 0.9), c, -0.2, 10, -0.15, rough=0.95), blob(b, (1.1, 0.5, 2.0), (0.9, 0.95, 1.1), w, 0.2, 8)
    for s in (-1, 1):
        blob(b, (1.05, 0.7 + s * 0.42, 5.4), (0.24, 0.38, 1.5), c, 0.3 * s, 8, 0.25, rough=0.95), blob(b, (1.17, 0.7 + s * 0.42, 5.4), (0.2, 0.22, 1.15), (0.62, 0.36, 0.26), 0.3 * s, 6, 0.25)
        b.ball((2.25, 0.62 + s * 0.62, 3.95), 0.17, IRON, 6, coat=1.0, rough=0.1), blob(b, (1.7, 0.6 + s * 0.55, 0.62), (0.8, 0.38, 0.36), w, 0, 6)
    b.ball((2.85, 0.6, 3.6), 0.16, IRON, 6)


def curling(b):
    for x, y, c, t in ((-1.8, 0.5, RED, 0.4), (3.4, -0.9, YELLOW, 1.7)):
        b.lathe((x, y, 0), [(1.3, 0), (2.05, 0.35), (2.4, 0.95), (2.4, 1.35), (2.0, 1.95), (1.2, 2.2), (0, 2.25)], (0.27, 0.29, 0.32), 16, pattern=22, rough=0.25, coat=0.8)
        b.lathe((x, y, 0.95), [(2.43, 0), (2.43, 0.4)], (0.62, 0.62, 0.62), 16, rough=0.5)
        s = P.Spot(b, x, y, 0, t)
        b.cylinder((x, y, 2.15), 1.0, 0.3, c, 12, rough=0.25, coat=0.8), tube(b, [s(-0.7, 0, 2.3), s(-0.7, 0, 3.1), s(-0.2, 0, 3.5), s(1.9, 0, 3.5)], 0.27, c, 6, rough=0.25, coat=0.8)


def small_igloo(b):
    patch(b, 5.6, 4.8, 0.3, n=20, edge=1.3)
    a = np.linspace(0, math.pi / 2, 8)
    b.lathe((0, 0.7, 0.2), np.column_stack([3.6 * np.cos(a), 3.4 * np.sin(a)]), WHITE, 18, rough=0.8, pattern=24, shade=1.0)
    for k in range(1, 4):                                                                           # the joints between the blocks
        t = k * 0.36
        b.lathe((0, 0.7, 0.2), [(3.63 * math.cos(t - 0.018), 3.43 * math.sin(t - 0.018)), (3.63 * math.cos(t + 0.018), 3.43 * math.sin(t + 0.018))], (0.24, 0.42, 0.62), 18)
    q = np.linspace(0, math.pi, 9)
    arch = lambda r: np.column_stack([-r * np.cos(q), r * 1.1 * np.sin(q)])
    s = spot(b, 0, 0.7, 0.2)
    s.slab(arch(1.15), arch(1.8), 2.4, 4.4, WHITE, **SOFT), s.face([(3.95, *p) for p in arch(1.2)], (1.5, 0.75, 0.22), pattern=255)
    b.bar((2.6, 2.2, 0.3), (2.6, 2.2, 6.2), 0.14, PINE, 5), cut(b, [(0, 0), (2.4, -0.75), (0, -1.5)], (2.7, 2.2, 6.1), 0.0, 0.08, RED)


# ---- row 1: scenes with firs, animals, stalls and people
def fir_family(b):
    patch(b, 19, 11, 0.7)
    for x, y, h, w in ((-9, 2.5, 21, 0.27), (1.5, 4.0, 16, 0.30), (11, 1.0, 12.5, 0.33), (-1.5, -4.5, 6.5, 0.36)):
        tree(b, x, y, 0.5, h, w, 5 if h > 12 else 4, 11, green=b.rng.uniform(0.2, 0.9))
    deer(b, 9.5, -5.6, 0.6, math.pi + 0.35, 4.6, False, (0.36, 0.20, 0.09), True)
    b.ball((14.5, -5, 0.2), 2.4, WHITE, 10, squash=0.6, **SOFT)


def wood_place(b):
    patch(b, 20, 11, 0.7)
    for x, y, h in ((-14.5, 3.5, 17), (15, 4.5, 22)):
        tree(b, x, y, 0.5, h, 0.27, 5, 11, green=0.3)
    for i in range(4):                                                                              # a pile of logs, a chopping block, somebody with a sledge
        for j in range(5 - i):
            x, z = (j - (4 - i) / 2) * 2.3, 1.75 + 2.0 * i
            drum(b, (x, 1.0 + 0.4 * ((i * 2 + j) % 3), z), (x, 8.5, z), 1.13, WOOD[(i + 2 * j) % 4], 8, (0.60, 0.40, 0.20), rough=0.9)
    blob(b, (0, 4.8, 8.8), (1.4, 3.9, 0.9), WHITE, 0, 10, **SOFT)
    for s in (-1, 1):
        for z, x in ((6.7, 2.7), (4.7, 3.9)):
            blob(b, (s * (x - 0.6), 4.8, z - 0.1), (0.8, 3.7, 0.6), WHITE, 0, 6, **SOFT)
    b.cylinder((-6.5, -5, 0.5), 1.9, 2.4, WOOD[1], 10, rough=0.9), b.cylinder((-6.5, -5, 2.9), 1.75, 0.05, (0.60, 0.40, 0.20), 10)
    b.bar((-6.2, -5, 3.2), (-3.4, -5.6, 5.6), 0.2, PINE, 5), b.box((-6.3, -5, 2.6), (1.5, 0.35, 1.0), RED, 0.2)
    for x, y, t in ((-9.2, -6.0, 0.4), (-8.4, -3.6, 1.2), (-4.2, -7.2, 2.0)):
        b.box((x, y, 0.6), (2.0, 0.8, 0.7), (0.60, 0.40, 0.20), t)
    person(b, 2.5, -5.4, 0.6, -0.4 + math.pi, GREEN, YELLOW, 5.2, "hold")
    s = sledge(b, 9.2, -5.6, 0.6, 0.2, 8.0)
    for v in (-0.9, 0.9):
        drum(b, s(-3.4, v, 2.7), s(2.6, v, 2.7), 0.85, WOOD[2], 8, (0.60, 0.40, 0.20))


def snowmen(b):
    patch(b, 18, 9.5, 0.6)
    snowman(b, -8.5, 1.5, 15, RED, 1, FRONT + 0.15), snowman(b, 1.5, 0.5, 12, BLUE, 0, FRONT - 0.1)
    for z, r in ((1.8, 1.75), (4.2, 1.25), (6.0, 0.9)):                                             # the small one is just being built
        b.ball((8.6, -1.5, z + 0.3), r, WHITE, 8, **SOFT)
    b.bar((8.6, -2.3, 6.3), (8.6, -3.3, 6.2), 0.14, (0.90, 0.28, 0.02), 5)
    person(b, 12.4, -1.4, 0.5, math.pi, YELLOW, BLUE, 4.4, "hold", n=6)
    b.ball((-1.8, -5.6, 1.7), 1.5, WHITE, 7, bumps=0.03, **SOFT), b.ball((14.5, 3.5, 0.3), 2.6, WHITE, 8, squash=0.7, **SOFT)


def reindeer_sleigh(b):
    patch(b, 22.4, 8.0, 0.5, power=4, wob=0.03)
    deer(b, -14.0, -1.6, 0.4, math.pi, 6.0, True, harness=RED), deer(b, -8.0, 2.4, 0.4, math.pi, 6.4, True, (0.24, 0.12, 0.05), harness=GOLD)
    for y in (-3.4, 3.4):
        tube(b, [(18.5, y, 0.9), (4.0, y, 0.8), (1.0, y, 1.4), (-0.6, y, 3.2), (0.2, y, 4.8), (1.6, y, 4.6)], 0.32, GOLD, 5, **METAL)
        for x in (6.5, 15):
            b.bar((x, y, 0.9), (x, y * 0.9, 3.4), 0.25, GOLD, 4, **METAL)
    side = [(2.5, 3.2), (16.5, 3.2), (18.8, 5.2), (19.4, 9.6), (17.4, 10.4), (15.6, 7.8), (9.5, 6.4), (4.6, 7.2), (2.0, 9.2), (0.8, 8.2), (1.4, 5.0)]
    for y in (-3.1, 3.1):
        cut(b, side, (0, y, 0), 0.0, 0.5, RED, GOLD, (10, 4.8), rough=0.3, coat=0.8)
    b.box((10, 0, 3.1), (15, 6.0, 0.6), WOOD[1], bottom=True), b.box((18.2, 0, 4.4), (0.8, 6.0, 5.6), RED, rough=0.3, coat=0.8), b.box((2.0, 0, 3.8), (0.8, 6.0, 4.2), RED, rough=0.3, coat=0.8)
    present(b, 12.6, 0.3, 3.7, 5.2, 5.6, GREEN, GOLD, 0.2), present(b, 7.2, -0.6, 3.7, 4.2, 3.8, BLUE, (0.80, 0.78, 0.70), -0.25), present(b, 8.0, 0.6, 7.5, 2.8, 2.2, YELLOW, RED, 0.3)
    b.ball((15.9, 0, 7.6), 2.3, (0.42, 0.25, 0.11), 9, squash=1.1, rough=0.95)
    for y in (-1.2, 1.4):
        b.bar((-9.8, y, 4.6), (2.0, y, 5.2), 0.1, DARK, 3)


def goods_stall(b, y, kind):
    """What lies on the counter of a stall"""
    for i, x in enumerate(np.linspace(-6.4, 6.4, 8)):
        if kind == "cake":
            [lambda: cut(b, [(0.75 * math.sin(a) * (1 - 0.30 * abs(math.cos(a / 2)) ** 6), 0.85 * math.cos(a)) for a in np.arange(10) * TAU / 10], (x, y, 6.55), 0.0, 0.3, (0.34, 0.14, 0.045), WHITE), lambda: b.lathe((x, y, 5.6), [(0.55, 0), (0.80, 0.8), (0.55, 1.4), (0, 1.6)], (0.52, 0.25, 0.08), 7)][i % 2]()
        else:
            b.lathe((x, y, 5.6), [(0.42, 0), (0.5, 1.0), (0.40, 1.0)], (RED, CREAM)[i % 2], 7)
            b.lathe((x, y, 6.5), [(0.42, 0), (0, 0.05)], (0.15, 0.05, 0.02), 7)


def stall(b, x, y, w, d, high, colors, kind="cake", ridge=False, z=0.5):
    """A stall of a Christmas market: boards below, a striped roof with snow, lamps, somebody who sells"""
    b.box((x, y - d / 2 + 1.0, z), (w, 1.8, 4.8), WOOD[2], rough=0.8, pattern=33, id=3), b.box((x, y - d / 2 + 0.7, z + 4.8), (w + 1.2, 3.2, 0.5), PINE, bottom=True)
    b.box((x, y + d / 2 - 0.4, z), (w, 0.8, high - 1), WOOD[1], rough=0.8, pattern=33, id=3)
    for s in (-1, 1):
        b.box((x + s * w / 2, y - d / 2 + 0.6, z), (0.9, 0.9, high), WOOD[3]), b.box((x + s * (w / 2 - 0.1), y, z), (0.6, d, 4.8), WOOD[2], rough=0.8, pattern=33, id=3)
    n, top = 8, z + high
    if ridge:                                                                                       # a roof with a ridge from left to right
        for i in range(n):
            x0, x1 = x - w / 2 - 1.4 + (w + 2.8) * i / n, x - w / 2 - 1.4 + (w + 2.8) * (i + 1) / n
            for s in (-1, 1):
                b.quad([(x0, y + s * (d / 2 + 2.2), top - 1.2), (x1, y + s * (d / 2 + 2.2), top - 1.2), (x1, y, top + 4.2), (x0, y, top + 4.2)][::1 if s < 0 else -1], colors[i % 2], rough=0.8, shade=1.0)
        P.Spot(b, x, y, 0, 0).slab(*P.snow_line(d * 0.33, top + 4.25, top + 1.4, 1.5), -w / 2 - 1.5, w / 2 + 1.5, WHITE, **SOFT)
        for s in (-1, 1):
            b.add([(x + s * w / 2, y - d / 2, top - 0.6), (x + s * w / 2, y + d / 2, top - 0.6), (x + s * w / 2, y, top + 3.9)], np.tile((s, 0, 0), (3, 1)), [(0, 1, 2)], WOOD[2])
    else:
        c = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]) * (w / 2 + 1.6, d / 2 + 2.0) + (x, y)
        for e in range(4):
            p, q = np.array((*c[e], top - 1.2)), np.array((*c[(e + 1) % 4], top - 1.2))
            m = n if e % 2 == 0 else 4
            for i in range(m):
                b.add([p + (q - p) * i / m, p + (q - p) * (i + 1) / m, (x, y, top + 6)], np.tile(np.cross(q - p, (x, y, top + 6) - p), (3, 1)), [(0, 1, 2)], colors[i % 2], rough=0.8, shade=1.0)
        pyramid(b, (x, y, top + 2.75), (w + 3.2) * 0.50, 3.7, WHITE, 0.0, (d + 4) / (w + 3.2), **SOFT)
        b.ball((x, y, top + 6.3), 0.8, GOLD, 7, **METAL)
    y0 = y - d / 2 - (2.2 if ridge else 2.0)
    for i in range(n):                                                                              # the edge of the cloth hangs down in rounds
        x0, x1 = x - w / 2 - 1.5 + (w + 3.0) * i / n, x - w / 2 - 1.5 + (w + 3.0) * (i + 1) / n
        b.add([(x0, y0, top - 1.2), (x1, y0, top - 1.2), (x1, y0, top - 2.2), ((x0 + x1) / 2, y0, top - 2.9), (x0, y0, top - 2.2)], np.tile((0, -1.0, 0.2), (5, 1)), [(0, 1, 2), (0, 2, 3), (0, 3, 4)], colors[i % 2], rough=0.8)
    string(b, (x - w / 2 - 1, y0 - 0.3, top - 2.6), (x + w / 2 + 1, y0 - 0.3, top - 2.6), 0.9, 8, r=0.38)


def cake_stall(b):
    patch(b, 13.5, 9.5, 0.55)
    stall(b, 0, 1.5, 16, 8, 12.0, (RED, (0.80, 0.77, 0.70)), "cake")
    goods_stall(b, -2.0, "cake")
    person(b, 1.0, 1.4, 0.5, FRONT, (0.80, 0.77, 0.70), RED, 6.0, "wave", n=6), person(b, -5.5, -6.2, 0.5, 1.3, BLUE, YELLOW, 4.6, "stand", n=6)
    cane(b, 9.6, -5.0, 0.4, 9.5, 0, 0.2, 0.55, 7)


def cocoa_stall(b):
    patch(b, 19, 9.5, 0.55)
    stall(b, -6.5, 2.0, 15, 7.5, 11.0, (GREEN, (0.80, 0.77, 0.70)), "cup", True)
    b.lathe((-10.5, -1.5, 5.6), [(1.3, 0), (1.45, 1.8), (1.0, 2.3), (0, 2.4)], (0.62, 0.25, 0.09), 9, **METAL)
    for i, x in enumerate((-7.2, -5.6, -4.0, -2.4, -0.8)):
        b.lathe((x, -1.9, 5.8), [(0.42, 0), (0.55, 1.1), (0.45, 1.05), (0, 1.0)], (RED, (0.80, 0.77, 0.70))[i % 2], 7)
    person(b, -5.0, 1.8, 0.5, FRONT, RED, WHITE, 6.0, "hold", n=6)
    for x, y in ((8.5, -2.5), (13.5, 3.0)):                                                          # barrels as tables
        b.lathe((x, y, 0.4), [(1.7, 0), (2.1, 1.8), (1.75, 3.7), (0, 3.72)], WOOD[2], 10, rough=0.7), b.lathe((x, y, 1.1), [(2.0, 0), (2.08, 0.4)], IRON, 10), b.lathe((x, y, 3.0), [(1.98, 0), (1.88, 0.4)], IRON, 10)
        b.lathe((x + 0.5, y - 0.5, 4.1), [(0.4, 0), (0.45, 0.95), (0, 0.9)], RED, 6)
    person(b, 11.8, -3.2, 0.5, math.pi, YELLOW, BLUE, 5.2, "hold", n=6), person(b, 5.4, -1.8, 0.5, -0.2, TEAL, RED, 5.0, "wave", n=6)


def snowmobile(b):
    patch(b, 16, 8.5, 0.5)
    s = P.Spot(b, -1.0, -0.5, 0.5, 0.18)
    body = [(-7.5, 2.2), (4.0, 2.0), (8.2, 3.0), (8.4, 4.0), (5.0, 5.8), (2.2, 6.4), (0.8, 5.0), (-7.6, 4.6)]
    for v, k in ((0, 2.4), ):
        q = np.array(body)
        for side in (-1, 1):
            s.face([(u, side * k * (0.62 if z > 5 else 1), z) for u, z in body][::-side], YELLOW, rough=0.22, coat=1.0)
        for (u0, z0), (u1, z1) in zip(body, body[1:] + body[:1]):
            k0, k1 = (k * (0.62 if z > 5 else 1) for z in (z0, z1))
            s.face([(u0, k0, z0), (u0, -k0, z0), (u1, -k1, z1), (u1, k1, z1)], IRON if u0 < 1 and z0 < 2.5 else YELLOW, rough=0.22, coat=1.0)
    for side in (-1, 1):
        s.box((-0.2, side * 2.46, 2.9), (13, 0.12, 0.7), IRON), s.box((5.4, side * 1.9, 4.2), (1.5, 0.9, 0.7), (5.0, 4.4, 3.0), pattern=255)
        s.bar((4.2, side * 1.6, 2.8), (6.0, side * 3.6, 1.0), 0.28, IRON, 5), s.bar((6.0, side * 3.6, 1.0), (6.0, side * 3.6, 0.3), 0.35, IRON, 5)
        tube(b, [s(2.2, side * 3.6, 0.25), s(8.0, side * 3.6, 0.25), s(9.6, side * 3.6, 1.0), s(10.0, side * 3.6, 1.9)], 0.42, RED, 5)
        tube(b, [s(-7.6, side * 1.4, 1.0), s(-6.8, side * 1.4, 0.2), s(1.8, side * 1.4, 0.2), s(2.6, side * 1.4, 1.2)], 0.35, IRON, 5)
    s.box((-3.2, 0, 0.25), (9.6, 3.0, 2.2), (0.02, 0.02, 0.022), rough=0.95), s.box((-3.6, 0, 4.7), (8.0, 3.0, 1.4), IRON, taper=0.9, rough=0.5), s.box((-7.4, 0, 4.6), (0.6, 3.0, 3.2), IRON)
    s.face([(4.6, -1.5, 5.9), (4.6, 1.5, 5.9), (2.9, 1.1, 8.6), (2.9, -1.1, 8.6)], (0.10, 0.20, 0.28), rough=0.05, coat=1.0), s.bar((1.4, -2.4, 7.4), (1.4, 2.4, 7.4), 0.25, IRON, 5), s.bar((2.0, 0, 6.2), (1.4, 0, 7.4), 0.25, IRON, 5)
    p = s(-1.6, 0, 6.1)
    person(b, p[0], p[1], p[2] - 0.15, 0.18, BLUE, RED, 5.8, "sit")
    tree(b, 12.2, 3.6, 0.4, 9.5, 0.32, 4, 10)
    for v in (-1.4, 1.4):                                                                           # its track
        s.box((-9.4, v, 0.0), (4.6, 1.0, 0.09), (0.36, 0.46, 0.62), rough=0.9)


def igloo_camp(b):
    patch(b, 20, 11.5, 0.6)
    a, s = np.linspace(0, math.pi / 2, 9), spot(b, -5.5, 2.2, 0.4, 0.25)
    b.lathe(s(0, 0, 0), np.column_stack([8.4 * np.cos(a), 7.9 * np.sin(a)]), WHITE, 26, rough=0.8, pattern=35, id=3)
    t = np.linspace(0, math.pi, 10)
    arch = lambda q: np.column_stack([-q * np.cos(t), q * np.sin(t) * 1.05])
    s.slab(arch(2.8), arch(4.2), 6.0, 11.0, WHITE, **SOFT), s.face([(8.6, *q) for q in arch(2.9)], (1.5, 0.75, 0.22), pattern=255)
    person(b, 6.0, -3.0, 0.5, FRONT - 0.5, RED, YELLOW, 5.4, "wave")
    b.bar((4.5, 6.0, 0.4), (4.5, 6.0, 16.5), 0.3, PINE, 6), cut(b, [(0.2, 0), (6.6, -1.9), (0.2, -3.8)], (4.5, 6.0, 16.2), 0.0, 0.15, YELLOW)
    for k, c in enumerate((RED, GREEN)):
        skis(b, 9.5 + 3.2 * k, 3.5, 0.4, 11.5 + k, c)
    sledge(b, 13.4, -4.2, 0.5, 2.8, 8.0, BLUE)


def skaters(b):
    """Clear dark ice, white tracks and three people who skate"""
    patch(b, 20, 11, 0.16, power=2.2, wob=0.03, edge=1.2, color=(0.26, 0.50, 0.64), rough=0.10, coat=0.9, pattern=0)
    for r0, r1, t in ((15, 7, 0.0), (9, 5.5, 0.4), (12, 3.2, -0.2)):
        a = np.linspace(0.3, 5.9, 26)
        b.ribbon(np.column_stack([r0 * np.cos(a) * math.cos(t) - r1 * np.sin(a) * math.sin(t), r0 * np.cos(a) * math.sin(t) + r1 * np.sin(a) * math.cos(t)]), 0.22, (0.72, 0.80, 0.86), 0.2)
    person(b, -8.5, -1.0, 0.18, 0.2, RED, WHITE, 6.2, "skate", (0.05, 0.05, 0.12)), person(b, 8.5, 1.5, 0.18, 2.6, YELLOW, GREEN, 5.6, "skate")
    person(b, 0.5, 4.5, 0.18, 3.6, TEAL, RED, 6.4, "up")
    for i in range(11):
        a = i * TAU / 11 + 0.2
        if abs(a - 4.5) > 0.7:
            blob(b, (19.0 * math.cos(a), 10.2 * math.sin(a), 0.1), (2.6, 1.3, b.rng.uniform(0.7, 1.4)), WHITE, a + 1.57, 8, **SOFT)


def ski_rack(b):
    patch(b, 17, 7.0, 0.55, power=3.6, wob=0.03)
    for x in (-10.5, 10.5):
        b.bar((x, -1.6, 0.4), (x, 0.6, 9.4), 0.5, WOOD[1], 6), b.bar((x, 3.0, 0.4), (x, 0.6, 9.4), 0.5, WOOD[1], 6)
    b.bar((-11.5, 0.5, 8.9), (11.5, 0.5, 8.9), 0.5, WOOD[2], 7), cap(b, 0, 0.5, 9.3, 23, 1.6, 0.8)
    for i, c in enumerate((RED, YELLOW, TEAL, BLUE, GREEN)):
        skis(b, -8.4 + 3.5 * i, -2.0, 0.4, 12.5 + 2.6 * ((i * 2) % 3), c, 0.0, 0.20)
    q = np.linspace(0, math.pi, 7)                                                                  # a snowboard
    board = [(1.35 * math.cos(a), 11.2 + 1.7 * math.sin(a)) for a in q] + [(-1.35 * math.cos(a), 1.6 - 1.3 * math.sin(a)) for a in q]
    cut(b, board, (9.0, -2.3, 0.4), 0.0, 0.3, (0.88, 0.28, 0.02), IRON, rough=0.25, coat=0.8)
    for z in (4.6, 8.6):
        b.box((9.0, -2.6, z), (2.5, 0.5, 0.9), IRON)
    b.ball((-13, -2, 0.4), 1.8, WHITE, 8, squash=0.7, **SOFT)
    person(b, 13.4, -2.4, 0.5, FRONT + 0.6, BLUE, YELLOW, 5.4, "wave")


def fire_place(b):
    patch(b, 16, 11.5, 0.55)
    b.lathe((0, -0.5, 0.5), [(1.5, 0), (0.6, 0.8), (0.8, 1.6), (3.0, 2.8), (3.3, 3.3), (2.9, 3.1), (0, 2.6)], (0.16, 0.085, 0.05), 14, rough=0.6, metal=0.5)
    for a in (0.3, 1.4, 2.5):
        b.bar((-2.2 * math.cos(a), -0.5 - 2.2 * math.sin(a), 3.4), (2.2 * math.cos(a), -0.5 + 2.2 * math.sin(a), 4.3), 0.42, DARK, 6)
    for i, (x, y, h, r) in enumerate(((0, -0.5, 5.6, 1.15), (-1.0, -0.2, 4.0, 0.85), (1.05, -0.8, 4.3, 0.85), (0.2, 0.6, 3.6, 0.8), (-0.2, -1.4, 3.2, 0.7))):
        b.lathe((x, y, 3.3), [(r * 0.55, 0), (r, h * 0.22), (r * 0.62, h * 0.55), (0, h)], (5.6, 1.7, 0.18) if i else (6.5, 2.9, 0.45), 7, pattern=255)
    for x, y, t in ((-9.5, 1.5, 1.25), (9.5, 1.5, -1.25), (0, 8.0, 0.0)):
        bench(b, x, y, 0.5, t, 9.5, snow=t == 0)
    person(b, -8.6, 0.2, 1.55, 0.0, BLUE, RED, 5.2, "sit", n=6), person(b, 8.7, 2.0, 1.55, math.pi, RED, WHITE, 5.4, "sit", n=6)
    person(b, 2.4, 6.6, 1.55, FRONT, GREEN, YELLOW, 4.8, "sit", n=6)
    return [(0, 0, 20, (2.2, 0.9, 0.25))]


def lamp_walk(b):
    """Three lamps with strings between them, a bench below"""
    patch(b, 21, 6.0, 0.55)
    tops = [lantern(b, x, 1.6, 0.4, h, a) for x, h, a in ((-17, 16.5, 2.6), (0, 19.5, 0), (17, 16.5, -2.6))]
    for i in (0, 1):
        x0, x1 = (-17, 0)[i], (0, 17)[i]
        string(b, (x0, 1.6, 14.0), (x1, 1.6, 14.0), 2.6, 10, r=0.45)
        string(b, (x0, 1.6, 11.6), (x1, 1.6, 11.6), 1.7, 9, flags=[(RED, GOLD, BLUE), (GREEN, RED, GOLD)][i])
    bench(b, -8.4, 2.0, 0.5, 0, 9.5, snow=True)
    person(b, -10.2, 1.8, 1.55, FRONT, TEAL, YELLOW, 5.2, "sit", n=6), person(b, 7.5, -0.6, 0.5, FRONT - 0.7, RED, GREEN, 5.4, "wave", n=6), person(b, 10.2, -1.0, 0.5, FRONT + 2.0, YELLOW, BLUE, 3.8, n=6)
    return [(p[0], p[1], 16, (1.8, 1.1, 0.5)) for p in tops]


def ice_fishing(b):
    patch(b, 16, 9, 0.5)
    c = [np.array(p, float) for p in ((-12, 7.0, 0.4), (-12, -3.0, 0.4), (-1, -3.0, 0.4), (-1, 7.0, 0.4))]      # a tent
    top = np.array((-6.5, 2.0, 13.2))
    for i in range(4):
        p, q = c[i], c[(i + 1) % 4]
        for j in range(4):
            u, w = p + (q - p) * j / 4, p + (q - p) * (j + 1) / 4
            b.add([u, w, top], np.tile(np.cross(q - p, top - p), (3, 1)), [(0, 1, 2)], ((0.88, 0.28, 0.02), (0.80, 0.76, 0.66))[j in (1, 2)] if i % 2 else ((0.88, 0.28, 0.02), (0.72, 0.18, 0.02))[j % 2], rough=0.8)
    b.add([(-8.6, -2.55, 0.5), (-4.4, -2.55, 0.5), (-6.5, -1.35, 8.0)], np.tile((0, -1.0, 0.2), (3, 1)), [(0, 1, 2)], (0.05, 0.035, 0.03)), pyramid(b, (-6.5, 2.0, 9.9), 3.6, 3.7, WHITE, **SOFT)
    b.lathe((6.8, -4.8, 0.45), [(2.5, 0), (2.3, 0.45), (1.75, 0.5), (1.6, 0.12), (0, 0.13)], [0.62, 0.74, 0.84], 14, rough=0.4), b.lathe((6.8, -4.8, 0.62), [(1.62, 0), (0, 0.01)], (0.01, 0.05, 0.10), 14, rough=0.03, coat=1.0)
    b.cylinder((6.5, 0.4, 0.4), 1.1, 1.7, WOOD[2], 9)
    person(b, 6.5, 0.4, 1.9, FRONT, GREEN, RED, 5.8, "sit")
    tube(b, [(6.7, -1.0, 3.6), (6.8, -3.0, 5.6), (6.8, -4.6, 6.2)], [0.16, 0.12, 0.06], PINE, 4), b.bar((6.8, -4.6, 6.2), (6.8, -4.8, 0.6), 0.04, IRON, 3)
    b.lathe((10.6, -2.4, 0.45), [(1.0, 0), (1.3, 2.0), (1.15, 2.0), (1.0, 1.2), (0, 1.2)], (0.45, 0.48, 0.52), 9, **METAL)
    for a in (0.3, -0.25):
        blob(b, (10.6 + a, -2.4, 2.4), (0.35, 0.2, 1.2), (0.50, 0.58, 0.64), 0.4, 7, a, rough=0.2, metal=0.5)
    b.ball((14, 3, 0.2), 2.6, WHITE, 9, squash=0.7, **SOFT)


def snow_fort(b):
    """Two walls of snow blocks and children who throw"""
    patch(b, 20, 8.5, 0.5)
    for x0, k in ((-13, 1), (13, -1)):
        for row in range(3):
            for i in range(4 - row // 2):
                b.box((x0 + k * (0.5 * row), -5.2 + 3.1 * i + 1.4 * (row % 2), 0.4 + 2.0 * row), (2.6, 2.9, 1.9), WHITE, b.rng.uniform(-0.06, 0.06), taper=0.94, **SOFT)
        b.bar((x0, 6.4, 0.4), (x0, 6.4, 12), 0.25, PINE, 5)
    cut(b, [(0, 0), (4.6, -1.5), (0, -3.0)], (-12.8, 6.4, 11.8), 0.0, 0.12, RED), cut(b, [(0, 0), (4.4, 0), (4.4, -2.8), (0, -2.8)], (13.2, 6.4, 11.8), math.pi, 0.12, BLUE)
    for x, y, look, c, h_, pose in ((-16.4, -2.2, 0, RED, GOLD, "wave"), (-16.2, 2.6, 0, GREEN, RED, "hold"), (16.6, -1.0, math.pi, BLUE, WHITE, "up"), (3.4, 2.0, 2.8, YELLOW, BLUE, "up")):
        person(b, x, y, 0.5, look, c, h_, 4.5, pose, n=6)
    for x, y in ((-3, -3), (-1.5, -2.2), (-2.5, -1.4), (0.8, -4.4), (6.5, -3.5)):
        b.ball((x, y, 1.0), 0.75, WHITE, 6, **SOFT)
    b.ball((-2.4, -2.2, 1.9), 0.75, WHITE, 6, **SOFT)


def signpost(b):
    patch(b, 10.5, 8, 0.6)
    b.bar((0, 0, 0.4), (0, 0, 20), 0.55, WOOD[1], 7), b.lathe((0, 0, 19.8), [(1.3, 0), (1.0, 0.9), (0, 1.5)], WHITE, 9, **SOFT)
    for z, k, c, t in ((17.2, 1, RED, 0.1), (14.3, -1, (0.80, 0.77, 0.70), -0.12), (11.4, 1, BLUE, -0.16), (8.6, -1, GREEN, 0.14)):
        cut(b, [(-k * 1.4, 0), (k * 6.2, 0), (k * 7.8, 1.1), (k * 6.2, 2.2), (-k * 1.4, 2.2)], (0, -0.7, z), t, 0.4, c, WOOD[2], (k * 3, 1.1), rough=0.6), b.box((k * 2.4 * math.cos(t), -0.7 + k * 2.4 * math.sin(t), z + 2.2), (7.4, 0.8, 0.5), WHITE, t, taper=0.93, **SOFT)
        s = spot(b, 0, -0.7, z, t)                                                                  # what is there: a peak, a cup, skis, a tree, as simple marks
        dark = IRON if c[0] > 0.75 else (0.80, 0.78, 0.72)
        if k > 0:
            s.face([(0.23, 1.6, 0.4), (0.23, 4.6, 0.4), (0.23, 3.1, 1.9)], dark)
        else:
            for v in (-4.2, -2.6):
                s.face([(0.23, v, 0.4), (0.23, v + 0.6, 0.4), (0.23, v + 0.6, 1.8), (0.23, v, 1.8)], dark)
    b.ball((-5.5, 2.5, 0.3), 3.0, WHITE, 11, squash=0.7, **SOFT), person(b, 5.0, -2.6, 0.5, FRONT + 2.6, (0.88, 0.28, 0.02), BLUE, 5.4, "wave")
    skis(b, -6.6, -0.6, 0.4, 7.6, YELLOW)


def hockey_goal(b):
    patch(b, 17, 9, 0.16, power=2.4, wob=0.03, edge=1.2, color=(0.26, 0.50, 0.64), rough=0.10, coat=0.9, pattern=0)
    tube(b, [(-6, 1, 0.2), (-6, 1, 8.2), (6, 1, 8.2), (6, 1, 0.2)], 0.42, RED, 7, rough=0.4)
    tube(b, [(-6, 1, 0.5), (-5.2, 6, 0.5), (5.2, 6, 0.5), (6, 1, 0.5)], 0.3, RED, 5)
    for x in (-6, 6):
        b.bar((x, 1, 8.2), (x * 0.87, 6, 0.5), 0.25, RED, 5)
    for t in np.linspace(0.08, 0.92, 9):                                                            # the net
        b.bar((-6 + 12 * t, 1.1, 8.0), (-5.2 + 10.4 * t, 5.9, 0.5), 0.09, WHITE, 3)
    for t in np.linspace(0.15, 0.9, 6):
        b.bar((-6 + 0.8 * t, 1 + 5 * t, 8.2 - 7.7 * t), (6 - 0.8 * t, 1 + 5 * t, 8.2 - 7.7 * t), 0.09, WHITE, 3)
    b.box((0, -2.2, 0.17), (15, 0.5, 0.05), RED)
    for x, y, look, c, h_ in ((0.6, -0.6, FRONT, (0.80, 0.78, 0.72), RED), (-10.5, -4.0, 0.35, BLUE, WHITE)):
        person(b, x, y, 0.2, look, c, h_, 6.0, "hold")
        s = P.Spot(b, x, y, 0.2, look)
        s.bar((1.4, -0.5, 4.0), (2.8, 0.9, 0.3), 0.16, PINE, 4), s.box((3.2, 1.3, 0.05), (1.6, 0.3, 0.6), IRON, bottom=True)
    b.cylinder((-5.4, -3.6, 0.2), 0.6, 0.4, (0.012, 0.012, 0.014), 9)
    for x, y, r in ((13, 5, 3.2), (-13.5, 5.5, 2.8), (14.5, -5, 1.8)):
        b.ball((x, y, 0.1), r, WHITE, 9, squash=0.5, **SOFT)


def ice_arch(b):
    """A gate of clear ice with lamps in it: people walk through"""
    patch(b, 15, 7.5, 0.5)
    a = np.linspace(0, math.pi, 11)
    for i in range(10):                                                                             # its stones, in turn light and dark
        s = spot(b, 0, 1.0, 0.4)
        o = lambda r, t: (-r * math.cos(t), r * 1.28 * math.sin(t))
        c = ICE if i % 2 else (0.20, 0.52, 0.74)
        lo, hi = (o(7.0, a[i]), o(7.0, a[i + 1])), (o(10.2, a[i]), o(10.2, a[i + 1]))
        for u, k in ((-2.0, -1), (2.0, 1)):
            s.face([(u, *lo[0]), (u, *hi[0]), (u, *hi[1]), (u, *lo[1])], c, **SLICK)
        for p, q in (lo, hi):
            s.face([(-2.0, *p), (2.0, *p), (2.0, *q), (-2.0, *q)], c, **SLICK)
    top = np.linspace(0.75, math.pi - 0.75, 7)
    spot(b, 0, 1.0, 0.4).slab([o(10.15, t) for t in top], [(o(10.15, t)[0], o(10.15, t)[1] + h) for t, h in zip(top, (0.1, 0.8, 1.2, 1.3, 1.2, 0.8, 0.1))], -2.3, 2.3, WHITE, **SOFT)
    for t in np.linspace(0.12, math.pi - 0.12, 12):
        x, z = o(6.7, t)
        b.ball((x, -1.0, z + 0.4), 0.38, BULB, 4, pattern=255)
    for x in (-12.0, 12.0):
        b.cylinder((x, -1.5, 0.4), 1.6, 3.2, ICE, 8, r2=1.4, **SLICK), cut(b, star(2.6), (x, -1.5, 6.0), 0.0, 0.8, (0.40, 0.68, 0.86), WHITE, **SLICK)
    person(b, -1.7, -1.4, 0.5, FRONT - 0.2, RED, WHITE, 5.4, "hold"), person(b, 1.9, -0.6, 0.5, FRONT, BLUE, YELLOW, 5.8)


def feeding_place(b):
    """Hay under a small roof and two deer"""
    patch(b, 18, 9.5, 0.6)
    for x in (-5, 5):
        for y in (0.5, 6):
            b.box((x, y, 0.4), (0.8, 0.8, 9.6), WOOD[1])
    s = P.Spot(b, 0, 3.2, 0, 0)
    s.slab([(-5.4, 8.4), (0, 12.6), (5.4, 8.4)], [(-5.4, 9.0), (0, 13.2), (5.4, 9.0)], -7.5, 7.5, WOOD[3]), s.slab(*P.snow_line(5.5, 13.2, 9.0, 1.9), -7.7, 7.7, WHITE, **SOFT)
    b.box((0, 3.2, 3.0), (9.4, 3.0, 0.5), WOOD[2], bottom=True), blob(b, (0, 3.2, 4.4), (4.6, 2.2, 1.7), (0.62, 0.42, 0.12), 0, 10, rough=1.0, pattern=3)
    for x in np.linspace(-4.4, 4.4, 7):
        b.bar((x - 0.4, 1.0, 5.8), (x + 0.2, 1.9, 3.0), 0.18, WOOD[2], 4)
    deer(b, -12.0, -4.6, 0.5, 0.45, 5.6, True), deer(b, 8.8, -3.6, 0.5, math.pi - 0.25, 4.8, False, (0.40, 0.23, 0.10), True)
    tree(b, 14, 4.5, 0.4, 13, 0.30, 4, 10)


def gift_tree(b):
    """A small Christmas tree with balls and presents"""
    patch(b, 13, 9, 0.6)
    skirts = tree(b, 0, 2.0, 0.5, 20, 0.33, 6, 12, 0.62, 0.7)
    for i, (r, z) in enumerate(skirts[:-1]):
        n = 7 - i
        for j in range(n):
            a = j * TAU / n + i * 0.9
            b.ball((r * 0.9 * math.cos(a), 2 + r * 0.9 * math.sin(a), z - 0.1), 0.62, (RED, GOLD, BLUE)[(i + j) % 3], 6, rough=0.12, coat=1.0)
    cut(b, star(2.0), (0, 2, 21.2), 0.0, 0.5, (3.4, 2.0, 0.4), pattern=255)
    present(b, -7.2, -1.8, 0.5, 4.4, 3.4, RED, (0.82, 0.78, 0.68), 0.3), present(b, -3.2, -4.6, 0.5, 3.0, 2.2, YELLOW, BLUE, -0.2), present(b, 6.2, -2.6, 0.5, 3.6, 4.4, BLUE, (0.82, 0.78, 0.68), -0.3)
    person(b, 2.0, -5.4, 0.5, 1.4, GREEN, RED, 4.2, "up", n=6)



# ---- row 2: whole houses and places
SKIN_OF = dict(log=dict(rough=0.8, pattern=35, id=1), plaster=dict(rough=0.9, pattern=4), stone=dict(rough=0.9, pattern=22), board=dict(rough=0.8, pattern=33, id=3))


def house(b, x, y, w, d, h, turn=0.0, wall=WOOD[0], kind="log", rise=0.37, side=False, over=4.0, front=6.0, thick=3.6, z=0.4, beam=None, lamps=True, base=5.0, knee=None):
    """The body of a house with a thick roof of snow. side: the long side of the roof looks to the front, not the gable.
    knee = (share of the half width, height): there the roof bends, steep below and flat above, like a barn. Gives back (its directions, height of the ridge, height of the eaves)"""
    s, k = spot(b, x, y, z, turn), SKIN_OF[kind]
    r, W, D = (spot(b, x, y, z, turn + math.pi / 2), d, w) if side else (s, w, d)
    beam, top, half, eave = np.array(wall) * 0.55 if beam is None else beam, h + W * rise, W / 2 + over, h - over * 2 * rise
    if base:
        s.box((0, 0, -0.4), (d + 1.4, w + 1.4, base), STONE, pattern=22, rough=0.9)
    s.box((0, 0, max(base - 1, 0)), (d, w, h - max(base - 1, 0)), wall, **k)
    for u in (-D / 2, D / 2) if not knee else ():
        r.face([(u, -W / 2, h), (u, W / 2, h), (u, 0, top)][::1 if u > 0 else -1], np.array(wall) * 1.08, **k)
    f, v = 3.0 if side else front, np.array([-1, 0, 1.0])
    line = eave + (top - eave) * (1 - abs(v))
    if knee:
        kv, top, eave = W / 2 * knee[0], knee[1] + 6.0, h - over * 0.9
        for u in (-D / 2, D / 2):
            r.face([(u, -W / 2, h), (u, W / 2, h), (u, kv, knee[1]), (u, 0, top), (u, -kv, knee[1])][::1 if u > 0 else -1], np.array(wall) * 1.08, **k)
        v = np.array([-half, -W / 2, -kv, 0, kv, W / 2, half]) / half
        line = np.interp(abs(v) * half, [0, kv, W / 2, half], [top, knee[1], h, eave])
    r.slab(np.column_stack([v * half, line]), np.column_stack([v * half, line + 1.1]), -D / 2 - 3, D / 2 + f, beam, rough=0.8)
    snow = P.snow_line(half + 0.4, top + 1.1, eave + 1.1, thick)
    if knee:
        q = np.array([half + 0.3, half - 0.6, W / 2 + 0.2, W / 2 * 0.6 + kv * 0.4, kv + 0.5, kv - 0.8, kv * 0.5, 0.0])
        z_ = np.interp(q, [0, kv, W / 2, half], [top, knee[1], h, eave]) + 1.0
        out, up = np.array([0.5, 1.6, 2.1, 2.2, 2.0, 1.3, 0.5, 0.0]), np.array([0.5, 1.3, 1.5, 1.7, 2.4, 2.9, 3.0, 2.8]) * thick / 3
        snow = [np.vstack([np.column_stack([-a, c]), np.column_stack([a, c])[-2::-1]]) for a, c in ((q, z_), (q + out, z_ + up))]
    r.slab(*snow, -D / 2 - 3.3, D / 2 + f + 0.4, WHITE, **SOFT)
    for v0 in (-half, half):
        for u in np.arange(-D / 2 - 2, D / 2 + f, 2.9):                                             # icicles
            if b.rng.random() < 0.6 and (v0 < 0 or not side):
                p, tall = r(u, v0, eave + 0.7), b.rng.uniform(1.2, 3.6)
                b.lathe(p - (0, 0, tall), [(0.02, 0), (0.34, tall)], (0.45, 0.66, 0.80), 4, rough=0.1, coat=1.0)
    if lamps:
        for t in np.linspace(0.05, 0.95, 7 if not side else 14):
            for v0 in (-1, 1) if not side else (0, ):
                b.ball(s(d / 2 + front + 0.6, v0 * half * t, eave + (top - eave) * (1 - t) - 0.4) if not side else r(-D / 2 - 2 + (D + 4) * t, -half - 0.3, eave - 0.1), 0.6, BULB, 4, pattern=255)
    return s, top, eave


def door(s, u, v, z, w, h, color, frame=(0.62, 0.57, 0.48), wreath=True):
    s.box((u + 0.2, v, z), (0.8, w + 1.4, h + 0.8), frame), s.box((u + 0.45, v, z), (0.8, w, h), color, rough=0.5), s.box((u + 0.55, v, z + h * 0.55), (0.8, w * 0.55, h * 0.28), WARM, pattern=255), s.box((u + 1.6, v, z - 0.5), (3.0, w + 2, 0.7), STONE)
    if wreath:
        tube(s.b, [s(u + 1.15, v + 0.95 * math.cos(a), z + h * 0.36 + 0.95 * math.sin(a)) for a in np.linspace(0, TAU, 8)], 0.36, (0.03, 0.17, 0.05), 4, False)


def balcony(s, u, w, z, deep, wood, n=12, legs=True):
    s.box((u + deep / 2, 0, z), (deep, w, 0.8), wood * 0.7, bottom=True), s.box((u + deep - 0.4, 0, z + 4.0), (0.7, w, 0.6), wood * 1.2, bottom=True), s.box((u + deep - 0.4, 0, z + 4.6), (1.0, w, 0.6), WHITE, taper=0.95, **SOFT)
    for v in np.linspace(-w / 2 + 0.8, w / 2 - 0.8, n):
        s.face([(u + deep - 0.2, v - 0.6, z + 0.8), (u + deep - 0.2, v + 0.6, z + 0.8), (u + deep - 0.2, v + 0.6, z + 4.0), (u + deep - 0.2, v - 0.6, z + 4.0)], wood * 1.1)
    for v in (-w / 2 + 0.4, w / 2 - 0.4):
        s.box((u + deep - 0.4, v, 0 if legs else z), (0.9, 0.9, z + 4.2 if legs else 4.2), wood * 0.8)
        if not legs:
            s.bar((u, v, z - 3.4), (u + deep - 0.6, v, z + 0.1), 0.4, wood * 0.8, 5)


def chimney(b, s, u, v, z0, z1, w=4.0):
    s.box((u, v, z0), (w, w, z1 - z0), STONE, pattern=22, rough=0.9), s.box((u, v, z1), (w + 1, w + 1, 0.8), STONE, bottom=True), b.ball(s(u, v, z1 + 0.9), w * 0.68, WHITE, 8, squash=0.45, **SOFT)


def path(b, x0, y0, y1, w, z=0.72, color=(0.40, 0.39, 0.38)):
    """Stones of a trodden way to a door"""
    n = max(int(abs(y1 - y0) / 1.9), 2)
    for i in range(n):
        y = y0 + (y1 - y0) * (i + 0.5) / n
        for k in range(2):
            b.box((x0 + (k - 0.5) * w * 0.5 + b.rng.uniform(-0.15, 0.15), y, z - 0.35), (w * 0.44, 1.5, 0.45), np.array(color) * b.rng.uniform(0.8, 1.15), b.rng.uniform(-0.1, 0.1), taper=0.92, rough=0.9)


def tall_chalet(b):
    """A high guest house of dark green boards with cream corners under a bent roof like a barn"""
    patch(b, 27, 19, 0.7)
    wall, cream = (0.028, 0.135, 0.105), np.array((0.74, 0.66, 0.50))
    s, top, eave = house(b, 0, 3.5, 29, 22, 33, wall=wall, kind="board", over=2.2, front=3.6, thick=3.0, beam=cream, lamps=False, knee=(0.70, 45.0))
    for z in (12.6, 22.6, 33.0):
        s.box((11, 0, z), (0.9, 29.4, 1.0), cream, bottom=True)
    for v in (-14.2, 14.2):
        s.box((10.8, v, 5), (1.2, 1.3, 28.2), cream)
    balcony(s, 11, 15, 22.6, 4.4, cream, 7, False)
    for v in (-9.5, 0, 9.5):
        P.window(s, 11, v, 15.0, 4.8, 5.6, YELLOW, v < 5), P.window(s, 11, v, 25.4, 4.8, 5.4, YELLOW)
    for v in (-5.2, 5.2):
        P.window(s, 11, v, 36.0, 4.4, 5.2, YELLOW)
    for v in (-9.5, 9.5):
        P.window(s, 11, v, 5.0, 4.6, 5.0, YELLOW)
    cut(b, star(2.5, 6, 0.5), tuple(s(11.4, 0, 45.6)), 0.0, 0.6, cream)
    for side in (-1, 1):
        for z in (6.0, 15.0, 25.4):
            P.window(s, side * 14.5, 1, z, 4.6, 5.2, YELLOW, side=True)
    door(s, 11, 0, 0.4, 4.6, 8.4, RED), chimney(b, s, -4, 7, 44, top + 4)
    path(b, 0, -14.5, -9, 4.5)
    tree(b, 21.5, -5, 0.5, 15, 0.31, 5, 10), tree(b, -21.5, -3, 0.5, 9.5, 0.34, 4, 10), person(b, 6.5, -13, 0.6, 2.4, RED, WHITE, 5.4, "wave"), skis(b, -8.4, -9.6, 0.5, 11, YELLOW)


def inn(b):
    """A broad inn: white walls with dark beams, red shutters, gables in the roof, tables outside"""
    patch(b, 41, 19.5, 0.7)
    wall, beam = (0.74, 0.67, 0.54), np.array(DARK) * 1.1
    s, top, eave = house(b, 0, 6, 62, 21, 20.5, wall=wall, kind="plaster", rise=0.44, side=True, over=3.5, beam=beam, thick=3.4)
    u = 10.5
    for z in (11.4, 19.0):
        s.box((u, 0, z), (1.0, 62, 0.9), beam, bottom=True)
    for v in np.linspace(-30.6, 30.6, 9):
        s.box((u, v, 4), (0.9, 0.9, 16), beam)
    for v in (-27, -11.5, 11.5, 27):
        for e in (-1, 1):
            s.bar((u + 0.25, v - 3.0 * e, 12.2), (u + 0.25, v + 3.0 * e, 19.0), 0.35, beam, 4)
    for v in (-19, -4, 4, 19):
        P.window(s, u, v, 13.0, 4.2, 4.8, RED, b.rng.random() < 0.8)
    for v in (-27, -19, -11.5, 11.5, 19, 27):
        P.window(s, u, v, 5.2, 4.4, 4.8, RED)
    door(s, u, 0, 0.4, 6.0, 8.6, GREEN)
    for v in (-20, 0, 20):                                                                          # gables in the roof
        s.box((7.0, v, 20), (11.0, 8.8, 10.0), wall, **SKIN_OF["plaster"]), s.face([(12.5, v - 4.4, 30), (12.5, v + 4.4, 30), (12.5, v, 34.0)], wall)
        s.slab(*[np.column_stack([q[:, 0] + v, q[:, 1]]) for q in P.snow_line(5.9, 34.6, 28.8, 1.9)], 0, 14.0, WHITE, **SOFT)
        P.window(s, 12.5, v, 24.8, 4.0, 4.8, RED)
    chimney(b, s, -2, -10, 27, top + 5), chimney(b, s, -2, 11, 27, top + 3)
    s.box((u + 3.0, -13, 15.0), (6.0, 0.35, 0.35), IRON, bottom=True), cut(b, [(2.2 * math.cos(a), 2.2 * math.sin(a)) for a in np.arange(12) * TAU / 12], tuple(s(u + 4.0, -13, 12.4)), 0.5, 0.4, GOLD, rough=0.4)      # the sign: a moon
    b.ball(s(u + 4.4, -12.6, 13.0), 1.6, beam, 8)
    for x in (-24, -11, 13, 26):                                                                    # tables with parasols
        b.cylinder((x, -11, 0.6), 0.4, 3.0, IRON, 6), b.cylinder((x, -11, 3.4), 2.7, 0.4, PINE, 10)
        for e in (-1, 1):
            b.cylinder((x + e * 4.3, -11.4, 0.6), 1.0, 1.9, WOOD[2], 7)
    for x in (-24, 26):
        n, c = 8, (RED, (0.80, 0.77, 0.70))
        b.bar((x, -11, 3), (x, -11, 13), 0.25, PINE, 5)
        for i in range(n):
            a, e = i * TAU / n, (i + 1) * TAU / n
            q = [(x + 5.6 * math.cos(a), -11 + 5.6 * math.sin(a), 10.2), (x + 5.6 * math.cos(e), -11 + 5.6 * math.sin(e), 10.2), (x, -11, 13.0)]
            b.add(q, np.tile((math.cos(a), math.sin(a), 1.5), (3, 1)), [(0, 1, 2)], c[i % 2], shade=1.0)
        b.lathe((x, -11, 11.9), [(2.4, 0), (1.4, 1.0), (0, 1.7)], WHITE, 8, **SOFT)
    for x, y, look, c, h_, pose in ((-28.3, -11.4, 0, BLUE, RED, "sit"), (-6.7, -11.4, math.pi, YELLOW, BLUE, "sit"), (30.3, -11.4, math.pi, GREEN, YELLOW, "sit"), (4.5, -9.5, -2.2, (0.75, 0.72, 0.66), RED, "hold")):
        person(b, x, y, 2.55 if pose == "sit" else 0.6, look, c, h_, 5.4, pose, n=6)


def bakery(b):
    """A narrow yellow house with steps in its gable, a shop window full of bread and a pretzel over the door"""
    patch(b, 25, 17.5, 0.7)
    wall, y = (0.80, 0.50, 0.17), 4.5
    s, top, eave = house(b, 0, y, 27, 22, 25, wall=wall, kind="plaster", rise=0.62, over=0.6, front=-0.6, thick=2.4, lamps=False)
    for i in range(6):                                                                              # the steps
        w, z = 29.4 - 5.0 * i, 24 + 3.45 * i
        s.box((10.9, 0, z), (2.0, w, 3.6), np.array(wall) * 1.08, **SKIN_OF["plaster"])
        for e in (-1, 1) if i < 5 else (0, ):
            s.box((10.9, e * (w / 2 - 1.3), z + 3.55), (2.6, 2.9 if i < 5 else 4.6, 1.1), WHITE, taper=0.86, **SOFT)
    u = 11.9
    for v in (-8, 0, 8):
        P.window(s, u - 0.8, v, 17.0, 4.2, 5.4, BLUE)
    for v in (-4, 4):
        P.window(s, u, v, 26.4, 4.0, 5.0, BLUE)
    s.box((u - 0.6, 0, 14.6), (1.6, 28.4, 1.0), (0.74, 0.67, 0.54), bottom=True)
    s.box((u - 0.5, -4.4, 2.2), (0.8, 15.4, 10.2), DARK), s.box((u - 0.4, -4.4, 3.2), (0.8, 14.0, 8.2), (2.4, 1.35, 0.5), pattern=255)
    for z in (3.4, 7.0):
        s.box((u + 0.4, -4.4, z), (1.6, 14, 0.35), PINE, bottom=True)
        for i, v in enumerate(np.linspace(-10, 1.2, 6)):
            blob(b, s(u + 0.7, v, z + 1.15), (0.95 + 0.4 * (i % 2), 0.55, 0.75), ((0.52, 0.25, 0.08), (0.66, 0.38, 0.13))[(i + int(z)) % 2], 0.0, 6)
    door(s, u - 0.6, 8.6, 0.4, 5.2, 9.0, BLUE, wreath=False)
    for i in range(8):                                                                              # the striped cloth over the window
        v0, v1, c = -12.6 + 2.05 * i, -12.6 + 2.05 * (i + 1), (BLUE, (0.80, 0.77, 0.70))[i % 2]
        s.face([(u, v0, 14.0), (u + 5.0, v0, 11.6), (u + 5.0, v1, 11.6), (u, v1, 14.0)][::-1], c, shade=1.0), s.face([(u + 5.0, v0, 11.6), (u + 5.0, v0, 10.4), (u + 5.0, (v0 + v1) / 2, 9.8), (u + 5.0, v1, 10.4), (u + 5.0, v1, 11.6)], c)
    a = np.linspace(-0.6, math.pi + 0.6, 12)                                                        # the pretzel
    knot = [(-1.2, 0, -2.4), (0.9, 0.2, 0.2)] + [(2.5 * math.cos(q), 0, 0.6 + 2.0 * math.sin(q)) for q in np.linspace(-0.5, math.pi + 0.5, 11)] + [(-0.9, -0.2, 0.2), (1.2, 0, -2.4)]
    s.bar((u, 8.6, 15.8), (u + 5.2, 8.6, 15.8), 0.25, IRON, 5), b.bar(s(u + 4.0, 8.6, 15.8), s(u + 4.0, 8.6, 14.8), 0.12, IRON, 4), tube(b, np.array(knot) + s(u + 4.0, 8.6, 12.4), 0.62, (0.52, 0.23, 0.06), 7, rough=0.3, coat=0.8)
    chimney(b, s, -4, 8, 28, top + 3)
    path(b, 8.6, -13.5, -8.5, 4.6)
    person(b, 3.4, -12, 0.6, 2.0, RED, YELLOW, 5.6, "hold", n=6), person(b, 0.9, -11.4, 0.6, 1.6, GREEN, WHITE, 4.0, "up", n=6)
    tree(b, 19.5, 1, 0.5, 12, 0.31, 5, 10), b.cylinder((-17, -9, 0.6), 1.9, 2.6, (0.50, 0.17, 0.07), 9), tree(b, -17, -9, 2.6, 8, 0.32, 4, 9, 0.6)


def ski_hire(b):
    """A house that is all roof, with a front of glass, big crossed skis and a rack"""
    patch(b, 33, 18.2, 0.7, power=3.8, wob=0.03)
    s, w, top, d = spot(b, 0, 4, 0.4), 36.0, 42.0, 22.0
    line = lambda k: [(-w / 2 * k, 0.2), (0, top * k), (w / 2 * k, 0.2)]
    s.slab(line(1.0), line(1.045), -d / 2 - 2, d / 2 + 4, WOOD[3])
    v = np.array([-1, -0.88, -0.6, -0.3, -0.08, 0, 0.08, 0.3, 0.6, 0.88, 1])
    z = 7 + (top * 1.045 - 6.5) * (1 - abs(v))
    k = np.array([0.4, 1, 1, 1, 0.9, 0.8, 0.9, 1, 1, 1, 0.4])
    s.slab(np.column_stack([v * (w / 2 - 2.0), z - 0.2]), np.column_stack([v * (w / 2 - 2.0) + np.sign(v) * 1.9 * k, z + 1.5 * k + 0.6]), -d / 2 - 2.4, d / 2 + 4.4, WHITE, **SOFT)
    u = d / 2
    s.face([(u, -w / 2 + 1, 0.4), (u, w / 2 - 1, 0.4), (u, 0, top - 2.4)], TEAL, rough=0.6), s.face([(-u, -w / 2 + 1, 0.4), (-u, w / 2 - 1, 0.4), (-u, 0, top - 2.4)][::-1], WOOD[2])
    half = lambda z_: (w / 2 - 1) * (1 - (z_ - 0.4) / (top - 2.8))
    for z0, z1, n in ((2.2, 11.4, 6), (15.0, 22.5, 4), (24.0, 31.0, 2)):                             # windows between beams
        for i in range(n):
            q = lambda t, z_, e: (u + 0.25, -half(z_) + 2 * half(z_) * t + e, z_)
            s.face([q(i / n, z0, 0.9), q((i + 1) / n, z0, -0.5), q((i + 1) / n, z1, -0.5), q(i / n, z1, 0.9)], WARM if (i + n) % 5 else (0.05, 0.10, 0.14), pattern=255 if (i + n) % 5 else 0, rough=0.05)
    s.box((u + 1.6, 0, 12.4), (4.2, 27, 1.0), WOOD[2], bottom=True), s.box((u + 3.4, 0, 16.2), (0.5, 22, 0.6), PINE, bottom=True)
    for v0 in np.linspace(-10.5, 10.5, 9):
        s.box((u + 3.4, v0, 13.4), (0.4, 0.6, 3.0), PINE)
    door(s, u, 0, 0.4, 5.4, 9.0, YELLOW, wreath=False)
    for e, c in ((-1, RED), (1, YELLOW)):                                                           # the crossed skis
        p, q = s(u + 4.7, -e * 7.0, 20.0), s(u + 4.7, e * 5.6, 37.0)
        way = (q - p) / np.linalg.norm(q - p)
        side = np.cross(way, (0, -1.0, 0)) * 0.95
        for o in (0, -0.4 - 0.2 * e):
            b.quad([p - side + (0, o, 0), p + side + (0, o, 0), q + side + (0, o, 0), q - side + (0, o, 0)], c, rough=0.3, coat=0.8), b.quad([q - side + (0, o, 0), q + side + (0, o, 0), q + way * 2.4 + side * 0.3 + (0, o - 0.6, 0), q + way * 2.4 - side * 0.3 + (0, o - 0.6, 0)], c, rough=0.3)
        b.quad([p + (q - p) * 0.40 - side + (0, -0.75, 0), p + (q - p) * 0.40 + side + (0, -0.75, 0), p + (q - p) * 0.60 + side + (0, -0.75, 0), p + (q - p) * 0.60 - side + (0, -0.75, 0)], (0.80, 0.78, 0.72), rough=0.3)
    b.bar((15, -10.5, 7), (27, -10.5, 7), 0.4, WOOD[2], 6)
    for x in (15, 27):
        b.bar((x, -10.5, 0.5), (x, -10.5, 7.4), 0.45, WOOD[1], 6)
    for i, c in enumerate((BLUE, RED, GREEN, YELLOW)):
        skis(b, 16.8 + 2.8 * i, -12.0, 0.5, 11 + 1.4 * (i % 2), c, 0.0, 0.18)
    path(b, 0, -13.5, -8.5, 5), person(b, -6.5, -12, 0.6, FRONT, BLUE, YELLOW, 5.6, "hold"), person(b, 11.2, -13, 0.6, 0.3, (0.88, 0.28, 0.02), WHITE, 5.2, n=6)
    tree(b, -25.5, -2, 0.5, 19, 0.29, 5, 10)


def little_church(b):
    """A white church whose tower wears an onion of copper"""
    patch(b, 36, 18, 0.8)
    wall, red = (0.76, 0.70, 0.58), (0.40, 0.085, 0.04)
    s, top, eave = house(b, 9, 6, 38, 18, 15.5, wall=wall, kind="plaster", rise=0.78, side=True, over=2.0, thick=3.2, beam=red, lamps=False)
    for v in (-10, 0, 10):                                                                          # high round windows
        for o, k, c, g in ((0.15, 1.35, (0.56, 0.50, 0.42), 0), (0.3, 1.0, (2.6, 1.4, 0.5), 255)):
            s.face([(9 + o, v - 1.8 * k, 6.6 - k)] + [(9 + o, v + 1.8 * k * math.cos(a), 11 + 2.2 * k * math.sin(a)) for a in np.linspace(math.pi, 0, 8)][::1] + [(9 + o, v + 1.8 * k, 6.6 - k)], c, pattern=g)
    for v in (-15, -5, 5, 15):
        s.box((9.6, v, 0), (2.4, 1.8, 12), wall, taper=0.8, **SKIN_OF["plaster"]), s.box((9.9, v, 11.9), (2.6, 2.4, 0.9), WHITE, taper=0.7, **SOFT)
    t = spot(b, -18, 3.5, 0.4)
    t.box((0, 0, -0.4), (15.4, 15.4, 5), STONE, pattern=22), t.box((0, 0, 4), (14, 14, 32), wall, **SKIN_OF["plaster"])
    for z in (22, 35.5):
        t.box((0, 0, z), (15.4, 15.4, 1.1), red, bottom=True)
    p = t(0, 0, 36.6)
    b.lathe(p, [(8.6, 0), (8.0, 1.6), (5.6, 3.6), (4.8, 5.0), (6.3, 7.0), (6.6, 9.0), (5.4, 11.6), (3.2, 13.8), (1.4, 15.6), (0.7, 17.6), (0.5, 19.5)], (0.42, 0.13, 0.045), 14, rough=0.35, metal=0.4)
    b.lathe(p + (0, 0, 0.35), [(8.7, 0), (8.0, 1.7), (6.3, 3.0)], WHITE, 14, **SOFT), b.lathe(p + (0, 0, 9.4), [(6.6, 0), (5.4, 2.7), (3.0, 4.8), (1.4, 6.4)], WHITE, 14, **SOFT)
    b.ball(p + (0, 0, 19.6), 1.0, GOLD, 8, **METAL), b.bar(p + (0, 0, 19.5), p + (0, 0, 24.0), 0.3, GOLD, 5, **METAL), b.bar(p + (-1.3, 0, 22.4), p + (1.3, 0, 22.4), 0.3, GOLD, 5, **METAL)
    for u in (7.0, ):
        t.face([(7.2, 3.8 * math.cos(a), 28.8 + 3.8 * math.sin(a)) for a in np.arange(18) * TAU / 18], (0.05, 0.13, 0.30)), t.face([(7.35, 3.2 * math.cos(a), 28.8 + 3.2 * math.sin(a)) for a in np.arange(18) * TAU / 18], (0.80, 0.77, 0.68))
        t.bar((7.5, 0, 28.8), (7.5, 0, 31.4), 0.25, IRON, 4), t.bar((7.5, 0, 28.8), (7.5, 1.6, 28.0), 0.3, IRON, 4)
        t.face([(7.2, -1.8, 14.0)] + [(7.2, 1.8 * -math.cos(a), 18 + 2.0 * math.sin(a)) for a in np.linspace(0, math.pi, 7)] + [(7.2, 1.8, 14.0)], (2.6, 1.4, 0.5), pattern=255)
    door(t, 7.2, 0, 0.4, 5.0, 8.6, WOOD[0]), t.box((9.0, 0, 9.9), (4.6, 8.6, 0.9), red, bottom=True), t.box((9.0, 0, 10.8), (5.0, 9.0, 1.1), WHITE, taper=0.8, **SOFT)
    path(b, -18, -14, -5, 4.6)
    fence(b, (-9, -12.5, 0.5), (26, -12.5, 0.5), 8, 3.2, WOOD[2]), tree(b, 30, -5, 0.5, 13, 0.27, 5, 10), tree(b, -31, -1, 0.5, 20, 0.25, 5, 10)
    person(b, -13, -12.6, 0.6, 2.4, BLUE, WHITE, 5.4, n=6), person(b, -24, -10.6, 0.6, 1.0, RED, GREEN, 5.0, "wave", n=6)


def ice_castle(b):
    """Towers of blue ice behind a wall with a gate"""
    patch(b, 38, 18, 0.7, color=(0.52, 0.64, 0.78))
    dark, tower = (0.05, 0.27, 0.52), dict(rough=0.12, coat=0.9, pattern=35, id=3)
    for x, y, r, h, tip, flag_ in ((0, 8, 7.4, 36, 19, RED), (-17, 7, 5.2, 25, 15, None), (17.5, 9, 5.6, 29.5, 16, None), (-28, -1, 4.4, 15.5, 11, YELLOW), (28, -1, 4.4, 15.5, 11, YELLOW)):
        b.lathe((x, y, 0.3), [(r * 1.18, 0), (r * 1.02, 3), (r, h * 0.9), (r * 1.2, h * 0.94), (r * 1.2, h)], CLEAR, 14, **tower)
        for i in range(7):
            a = i * TAU / 7
            b.box((x + r * 1.08 * math.cos(a), y + r * 1.08 * math.sin(a), h + 0.2), (1.2, r * 0.45, 2.0), CLEAR, a, taper=0.9, **SLICK)
        b.lathe((x, y, h), [(r * 1.02, 0), (r * 0.62, tip * 0.42), (r * 0.2, tip * 0.82), (0, tip)], dark, 10, smooth=False, **SLICK)
        b.lathe((x, y, h + tip * 0.62), [(r * 0.47, 0), (r * 0.24, tip * 0.18), (0, tip * 0.42)], WHITE, 10, **SOFT)
        for i, (a, up) in enumerate(((-1.95, 0.45), (-1.2, 0.62), (-1.57, 0.78))):
            if up * h > 11:
                s = P.Spot(b, x + (r + 0.05) * math.cos(a), y + (r + 0.05) * math.sin(a), up * h, a)
                s.face([(0.15, -0.9, -2.0), (0.15, 0.9, -2.0), (0.15, 0.9, 0.8), (0.15, 0, 2.2), (0.15, -0.9, 0.8)], (2.7, 1.5, 0.5), pattern=255)
        if flag_:
            b.bar((x, y, h + tip - 1), (x, y, h + tip + 6), 0.2, IRON, 4), cut(b, [(0, 0), (4.6, -1.4), (0, -2.8)], (x + 0.1, y, h + tip + 5.8), 0, 0.12, flag_)
    s = spot(b, 0, -2.5, 0.3)
    for v, w in ((-15.5, 19), (15.5, 19)):
        s.box((0, v, 0), (3.6, w, 11), (0.20, 0.47, 0.70), **SLICK)
        for z in (3.6, 7.2):
            s.box((0, v, z), (3.75, w, 0.28), WHITE, bottom=True)
        for i in range(5):
            s.box((0.9, v - w / 2 + 1.9 + i * w / 5, 11), (1.6, 2.2, 2.2), CLEAR, **SLICK), s.box((0.9, v - w / 2 + 1.9 + i * w / 5, 13.2), (1.8, 2.4, 0.6), WHITE, taper=0.8, **SOFT)
    a = np.linspace(math.pi, 0, 11)
    s.slab([(4.0 * math.cos(q), max(9.0 * math.sin(q) ** 0.8, 0)) for q in a], [(6.6 * math.cos(q), max(15.5 * math.sin(q) ** 0.7, 0)) for q in a], -2.6, 2.8, dark, **SLICK)
    s.face([(-2.4, 4.2 * math.cos(q), max(9.2 * math.sin(q) ** 0.8, 0)) for q in a[::-1]], (0.03, 0.12, 0.22)), cut(b, star(1.9, 6, 0.4), (0, -5.6, 12.6), 0, 0.5, WHITE, **SLICK)
    for i in range(4):
        s.box((3.4 + 1.6 * i, 0, 0), (1.6, 10 + 1.2 * i, 2.0 - 0.5 * i), (0.52, 0.70, 0.84), **SLICK)
    for x in (-10, 10):
        b.lathe((x, -11.5, 0.5), [(1.5, 0), (1.0, 1), (0.8, 4.4), (1.3, 5.2)], CLEAR, 8, **SLICK), b.ball((x, -11.5, 6.6), 1.5, (0.55, 0.78, 0.92), 8, rough=0.05, coat=1.0)
    person(b, -3.4, -14.2, 0.6, 1.0, RED, WHITE, 5.4, "up"), person(b, 15.5, -11.4, 0.6, 2.4, YELLOW, BLUE, 5.2, "wave", n=6)


def sledge_hill(b):
    """A round hill, tracks down its front and children on sledges (low)"""
    rx, ry, H, n, m = 43.0, 19.5, 14.5, 40, 12
    top = lambda x, y: H * np.clip(1 - np.clip(((x - 3) / rx) ** 2 + ((y - 7) / (ry + 7)) ** 2, 0, 1) ** 0.9, 0, 1) ** 1.35 * (1 + 0.16 * np.sin(x * 0.16 + 1)) + 0.25
    a, q = np.meshgrid(np.linspace(0, TAU, n + 1), np.linspace(0, 1, m) ** 0.9)
    w = 1 - 0.05 + 0.05 * np.sin(3 * a + 1) * np.cos(2 * a)
    x, y = rx * q * np.cos(a) * w, ry * q * np.sin(a) * w
    z = top(x, y) * np.clip((1 - q) * 9, 0, 1)
    e = 0.4
    N = np.stack([top(x - e, y) - top(x + e, y), top(x, y - e) - top(x, y + e), np.full_like(x, 2 * e)], 2)
    groove = np.minimum(np.abs(x + 10 + 0.12 * y), np.abs(x - 12 + 0.25 * y))
    col = np.where((groove < 2.2)[..., None], (0.44, 0.54, 0.68), WHITE)
    g = np.arange((m - 1) * (n + 1)).reshape(m - 1, n + 1)[:, :-1].ravel()
    b.add(np.stack([x, y, z], 2).reshape(-1, 3), N.reshape(-1, 3), np.concatenate([np.stack([g, g + n + 1, g + n + 2], 1), np.stack([g, g + n + 2, g + 1], 1)]), col.reshape(-1, 3), **SOFT)
    for x0, lean in ((-10, -0.12), (12, 0.10)):
        for o in (-1.35, 1.35):
            for y0, y1 in zip(np.linspace(7, -14.5, 14)[:-1], np.linspace(7, -14.5, 14)[1:]):
                p = [(x0 + o + e + lean * (y_ - 7), y_) for y_, e in ((y0, -0.45), (y1, -0.45), (y1, 0.45), (y0, 0.45))]
                b.quad([(*q_, float(top(*q_)) * min((1 - math.hypot(q_[0] / rx, q_[1] / ry)) * 9, 1) + 0.30) for q_ in p], (0.27, 0.38, 0.56), rough=0.8, shade=1.0)
    for x, y, c, h_, pose in ((-8.7, -3.5, RED, YELLOW, "up"), (11.4, 0.5, BLUE, WHITE, "sit")):
        z0, z1 = float(top(x, y - 3)), float(top(x, y + 3))
        slope, k = math.atan2(z1 - z0, 6), len(b.v)
        sledge(b, 0, 0, 0, FRONT, 7.5, RED if c == BLUE else IRON), person(b, 0, 0.8, 1.7, FRONT, c, h_, 4.8, "sit", n=6)
        for v in b.v[k:]:                                                                           # sledge and child lie on the slope
            q_, s_, c_ = v["pos"][:, :3] / 32767 * b.extent, math.sin(slope), math.cos(slope)
            v["pos"][:, :3] = np.round(np.stack([q_[:, 0] + x, y + c_ * q_[:, 1] - s_ * q_[:, 2], float(top(x, y)) + 0.05 + s_ * q_[:, 1] + c_ * q_[:, 2]], 1) / b.extent * 32767)
    for x, y, look, c, h_, pose, h in ((4.5, 6.5, FRONT, GREEN, RED, "up", 5.0), (-17, 2, FRONT + 0.6, YELLOW, BLUE, "wave", 4.6), (24, -3.5, 2.4, (0.88, 0.28, 0.02), WHITE, "hold", 5.0), (-3, -13, 1.6, TEAL, YELLOW, "wave", 5.4)):
        person(b, x, y, float(top(x, y)) - 0.05, look, c, h_, h, pose, n=6)
    s = sledge(b, 28.2, -4.8, float(top(28.2, -4.8)) - 0.1, 2.4, 7.0, BLUE)
    for x, y, h in ((-31, 2, 13.5), (-25.5, -6, 8.5), (33, 3.5, 11.5)):
        tree(b, x, y, float(top(x, y)) - 0.5, h, 0.32, 5, 10)
    for i in range(5):                                                                              # small flags beside the track, pointed and square in turn
        x, y = 16.5 - 0.3 * i, 3.5 - 3.6 * i
        z0 = float(top(x, y))
        b.bar((x, y, z0 - 0.2), (x, y, z0 + 3.8), 0.16, PINE, 4), cut(b, [(0, 0), (2.4, -0.8), (0, -1.6)] if i % 2 else [(0, 0), (2.0, 0), (2.0, -1.5), (0, -1.5)], (x, y, z0 + 3.8), 0, 0.1, RED if i % 2 else BLUE)
    fence(b, (-24, -13.2, 0.8), (-10, -15.6, 0.8), 5, 2.8)
    for x in (-10, 12):                                                                             # a start flag on the top
        b.bar((x - 3.4, 8, float(top(x - 3.4, 8)) - 0.3), (x - 3.4, 8, float(top(x - 3.4, 8)) + 6), 0.2, PINE, 4), cut(b, [(0, 0), (3.6, -1.1), (0, -2.2)] if x < 0 else [(0, 0), (3.4, 0), (3.4, -2.2), (0, -2.2)], (x - 3.3, 8, float(top(x - 3.4, 8)) + 5.9), 0, 0.1, RED if x < 0 else BLUE)


def mountain_hut(b):
    """A hut of stone on a rock, with stairs, a terrace and a flag"""
    patch(b, 32.5, 18.5, 0.8, -1.5, 0, power=3.6, wob=0.03)
    rock = dict(pattern=22, rough=0.95, bumps=0.16)
    for x, y, r, k in ((0, 2.5, 16, 0.93), (-13, 0, 11, 0.95), (13.5, 2, 11.5, 0.95), (4, -8, 7.5, 0.95), (21, -4, 5, 0.9)):
        b.ball((x, y, -0.5), r, (0.27, 0.25, 0.245), 14, squash=k, **rock)
    for x, y, r, k, lo in ((-13, 0, 11, 0.95, 0.75), (13.5, 2, 11.5, 0.95, 0.75), (4, -8, 7.5, 0.95, 0.70), (21, -4, 5, 0.9, 0.5), (0, 2.5, 16, 0.93, 0.62)):      # snow lies on the round tops
        e = np.linspace(lo, math.pi / 2, 6)
        b.lathe((x, y, -0.5), np.vstack([(r * 0.96 * math.cos(lo), r * k * 0.93 * math.sin(lo))] + [(r * 1.075 * math.cos(q), r * k * 1.10 * math.sin(q)) for q in e]), WHITE, 14, **SOFT)
    b.box((0, 2, 12), (37, 24, 2.2), WOOD[1], bottom=True)                                          # the terrace
    s, top, eave = house(b, 5, 5, 23, 16, 26.5, wall=(0.36, 0.34, 0.33), kind="stone", rise=0.66, over=2.6, front=3.4, z=0.0, base=0, beam=np.array(WOOD[3]), lamps=False)
    s.box((8.1, 0, 26.5 - 0.6), (0.6, 23.4, 0.9), WOOD[3], bottom=True)
    for v in (-7, 7):
        P.window(s, 8, v, 17.6, 4.4, 5.0, RED)
    P.window(s, 8, 0, 27.6, 4.2, 4.6, RED), door(s, 8, 0, 14.2, 4.6, 8.4, BLUE), chimney(b, s, -3, -6, 28, top + 3)
    for x in np.linspace(-18, 18, 9):
        b.box((x, -9.6, 14.2), (0.6, 0.6, 3.6), PINE)
    b.box((0, -9.6, 17.6), (37, 0.8, 0.6), PINE, bottom=True), b.box((0, -9.6, 18.2), (37, 1.0, 0.6), WHITE, taper=0.96, **SOFT)
    for x in (-18, 18):
        b.box((x, 2, 17.6), (0.8, 23, 0.6), PINE, bottom=True), b.bar((x * 0.98, -9.2, 0.3), (x * 0.98, -9.2, 12.4), 0.7, WOOD[1], 6)
    for i in range(7):                                                                              # stairs
        b.box((-21.5 + 0.05 * i, -12.8 + 1.75 * i, 0.4), (6.4, 1.8, 1.97 * (i + 1)), np.array((0.40, 0.38, 0.36)) * (0.85 + 0.3 * (i % 2)), rough=0.9)
        b.box((-21.5 + 0.05 * i, -12.6 + 1.75 * i, 0.4 + 1.97 * (i + 1)), (5.2, 1.3, 0.3), WHITE, **SOFT)
    b.bar((-13.5, -6, 14.2), (-13.5, -6, 38.2), 0.4, PINE, 6), b.ball((-13.5, -6, 38.4), 0.8, GOLD, 7, **METAL), b.quad([(-13.4, -6, 38), (-4.6, -6.7, 37.4), (-4.6, -6.7, 32.2), (-13.4, -6, 32.8)], RED, shade=1.0)
    for o in (-0.12, 0.12):                                                                         # its sign: a white peak
        b.add([(-11.6, -6.15 + o, 33.7), (-6.4, -6.55 + o, 33.3), (-9.0, -6.35 + o, 36.6)], np.tile((0, -1.0, 0), (3, 1)), [(0, 1, 2)], WHITE, shade=1.0)
    person(b, -9.0, -7.4, 14.2, FRONT, YELLOW, BLUE, 5.4, "wave"), person(b, 14.6, -7.6, 14.2, FRONT, GREEN, WHITE, 5.2, "hold"), tree(b, 26, 4, 0.4, 17, 0.28, 5, 10)


def ice_garden(b):
    """A small park with figures of ice on pillars (low)"""
    patch(b, 46, 17.5, 0.55, n=40)
    for x0, x1, y in ((-41, -5, 12.5), (5, 41, 12.5)):                                              # hedges under snow
        blob(b, ((x0 + x1) / 2, y, 1.6), ((x1 - x0) / 2, 2.0, 3.2), (0.025, 0.095, 0.035), 0, 12, pattern=21, rough=0.9), blob(b, ((x0 + x1) / 2, y, 3.6), ((x1 - x0) / 2 * 0.97, 1.9, 1.7), WHITE, 0, 12, **SOFT)
    b.ribbon([(-38, -7), (-28, -7), (-15, -9.5), (0, -10.5), (15, -9.5), (28, -7), (38, -7)], 5.0, (0.40, 0.47, 0.56), 0.62, rough=0.9), b.ribbon([(0, -8.5), (0, 0), (0, 13)], 5.0, (0.40, 0.47, 0.56), 0.64, rough=0.9)
    def pillar(x, y, h=2.6, r=3.2):
        b.lathe((x, y, 0.5), [(r, 0), (r, h * 0.8), (r * 0.9, h)], (0.42, 0.42, 0.44), 10, pattern=22), b.lathe((x, y, 0.5 + h), [(r * 0.9, 0), (0, 0.5)], WHITE, 10, **SOFT)
        return 0.6 + h
    z = pillar(-29, 2, 2.4, 4.6)                                                                    # a swan
    blob(b, (-28.6, 2, z + 2.6), (4.6, 2.5, 2.5), CLEAR, 0, 12, 0.1, **SLICK)
    tube(b, [(-32.4, 2, z + 3.0), (-34.2, 2, z + 5.6), (-33.0, 2, z + 8.4), (-32.4, 2, z + 10.6), (-33.6, 2, z + 12.2), (-35.2, 2, z + 11.8)], [1.5, 1.0, 0.8, 0.75, 0.95, 0.7], CLEAR, 8, **SLICK)
    tube(b, [(-35.2, 2, z + 11.8), (-36.8, 2, z + 11.0)], [0.55, 0.1], (0.80, 0.40, 0.05), 6)
    for e in (-1, 1):
        blob(b, (-26.8, 2 + e * 2.2, z + 4.4), (4.4, 0.6, 2.4), (0.42, 0.68, 0.85), e * -0.12, 10, -0.5, **SLICK)
    z = pillar(-13.5, 3, 3.2)                                                                       # a star
    cut(b, star(5.4), (-13.5, 3, z + 5.2), 0.15, 1.6, CLEAR, (0.62, 0.80, 0.90), **SLICK), cut(b, star(3.0), (-13.5, 3, z + 5.2), 0.15, 2.0, (0.07, 0.30, 0.56), **SLICK)
    z = pillar(13.5, 3, 3.0)                                                                        # a fish that jumps
    tube(b, [(10.6, 3, z + 0.2), (10.4, 3, z + 3.0), (11.6, 3, z + 6.0), (14.2, 3, z + 8.2), (17.0, 3, z + 8.2), (18.6, 3, z + 7.0)], [0.4, 1.0, 1.9, 2.1, 1.4, 0.2], CLEAR, 9, **SLICK), cut(b, [(-3, 0.6), (0, -0.4), (3, 0.6), (1.2, 2.6), (0, 1.6), (-1.2, 2.6)], (10.6, 3, z - 0.1), 0, 0.7, (0.07, 0.30, 0.56), **SLICK), cut(b, [(-1.6, 0), (1.6, -0.6), (-0.4, 3.0)], (13.2, 3, z + 9.0), 0, 0.5, (0.07, 0.30, 0.56), **SLICK), b.ball((17.0, 1.6, z + 8.6), 0.35, IRON, 5)
    z = pillar(30, 2, 2.2, 4.8)                                                                     # a bear that sits
    blob(b, (30, 2, z + 3.4), (3.0, 2.8, 3.6), CLEAR, 0, 10, **SLICK), b.ball((30, 1.0, z + 8.0), 2.3, CLEAR, 12, **SLICK), blob(b, (30, -1.2, z + 7.5), (1.0, 1.0, 0.8), (0.62, 0.80, 0.90), 0, 8, **SLICK), b.ball((30, -2.2, z + 7.8), 0.35, IRON, 6)
    for e in (-1, 1):
        b.ball((30 + e * 1.7, 1.2, z + 9.9), 0.8, CLEAR, 7, **SLICK), blob(b, (30 + e * 2.4, -0.9, z + 1.2), (1.1, 2.0, 1.1), CLEAR, 0, 8, **SLICK), blob(b, (30 + e * 2.7, 0.2, z + 4.4), (0.9, 1.1, 2.2), CLEAR, 0, 8, **SLICK), b.ball((30 + e * 0.8, -1.0, z + 8.8), 0.28, IRON, 5)
    for x in (-21, 21.5):
        lantern(b, x, -4.0, 0.5, 13.5)
    bench(b, -4.8 - 2, 1.5, 0.55, 0, 8.5, snow=True)
    for x, y, look, c, h_, pose in ((-23.5, -9, 1.9, RED, WHITE, "wave"), (3.5, -10, 0.4, YELLOW, GREEN, "stand"), (6.0, -8.8, 0.6, BLUE, RED, "hold"), (35.5, -8.2, 2.2, GREEN, YELLOW, "up")):
        person(b, x, y, 0.65, look, c, h_, 5.3 if pose != "hold" else 4.0, pose, n=6)


def market_row(b):
    """A Christmas market: two stalls and a high wooden tower with floors that turn"""
    patch(b, 47, 18.5, 0.6, n=38)
    stall(b, -31, 2.5, 19, 9, 13.5, (RED, (0.80, 0.77, 0.70)), "cake")
    stall(b, 31, 2.5, 19, 9, 12.5, (BLUE, (0.80, 0.77, 0.70)), "cup", True)
    for i in range(5):                                                                              # stars and hearts of cake hang and lie in the stalls
        blob(b, (-38 + 2.8 * i, -1.6, 6.5), (0.9, 0.7, 0.8), ((0.52, 0.25, 0.08), (0.66, 0.38, 0.13))[i % 2], 0, 5), b.lathe((24 + 2.8 * i, -1.6, 5.8), [(0.6, 0), (0.75, 0.9), (0.3, 1.5), (0.45, 1.9)], (RED, GOLD, GREEN)[i % 3], 7, rough=0.2, coat=0.8)
    z, wood = 0.5, np.array(WOOD[2]) * 1.2
    for i, (r, h) in enumerate(((11.0, 9.5), (8.2, 8.4), (5.8, 7.4), (3.8, 6.0))):                  # the tower
        b.cylinder((0, 4, z), r, 1.1, (RED, GREEN)[i % 2], 14, rough=0.6), b.cylinder((0, 4, z + 1.1), r * 0.94, 0.25, wood, 16)
        n = 8 - i
        for j in range(n):
            a = (j + 0.5) * TAU / n
            b.bar((r * 0.88 * math.cos(a), 4 + r * 0.88 * math.sin(a), z + 1), (r * 0.84 * math.cos(a), 4 + r * 0.84 * math.sin(a), z + h), 0.32, (0.80, 0.77, 0.70), 5)
            if i < 3:
                a += TAU / n / 2
                b.ball((r * 1.0 * math.cos(a), 4 + r * 1.0 * math.sin(a), z + 1.5), 0.55, BULB, 4, pattern=255)
        if i == 0:
            present(b, -4.2, -2.6, z + 1.3, 3.4, 3.0, BLUE, GOLD, 0.3), tree(b, 4.4, 0.2, z + 1.3, 6.6, 0.34, 3, 7, 0.3)
        elif i == 1:
            for x in (-3.4, 0, 3.4):
                b.lathe((x, -0.6 - (x == 0), z + 1.3), [(0.9, 0), (0.55, 1.8), (0.65, 2.6), (0, 3.0)], (BLUE, GOLD, BLUE)[int(x / 3.4) + 1], 7), b.ball((x, -0.6 - (x == 0), z + 4.8), 0.62, SKIN, 6)
        elif i == 2:
            b.lathe((0, 1.0, z + 1.3), [(0.7, 0), (0.95, 1.0), (0.5, 2.4), (0, 2.6)], GOLD, 8, **METAL)
        b.lathe((0, 4, z + 1.1), [(r * 0.3, 0), (r * 0.24, h)], wood, 7)
        z += h
    b.cylinder((0, 4, z), 4.0, 0.8, RED, 12)
    for j in range(10):                                                                             # the wings on its top
        a = j * TAU / 10
        d, q = np.array((math.cos(a), math.sin(a), 0)), np.array((-math.sin(a), math.cos(a), 0))
        o = np.array((0, 4, z + 2.6))
        b.quad([o + d * 1.0 - q * 0.4, o + d * 9.4 - q * 1.2 - (0, 0, 0.7), o + d * 9.4 + q * 1.2 + (0, 0, 0.7), o + d * 1.0 + q * 0.4], (PINE, WOOD[2])[j % 2], shade=1.0)
    b.lathe((0, 4, z + 0.8), [(1.2, 0), (1.3, 1.8), (0.9, 3.0), (0, 4.4)], RED, 8)
    for e in (-1, 1):
        string(b, (e * 21, -1.5, 12.0), (e * 5.0, 4, 26.5), 3.0, 5, r=0.55)
        lantern(b, e * 16.5, -7, 0.5, 13.0)
    for x, y, look, c, h_, pose, h in ((-33, -7.5, 1.5, BLUE, YELLOW, "hold", 5.4), (-5, -11.5, 1.3, YELLOW, BLUE, "up", 4.0), (6.0, -11, 1.9, RED, WHITE, "stand", 5.6), (33.5, -8, 1.7, (0.88, 0.28, 0.02), GREEN, "hold", 5.0)):
        person(b, x, y, 0.55, look, c, h_, h, pose, n=5)


def rink(b):
    """An ice rink with a white fence, people who skate and a string of lamps around it (low)"""
    patch(b, 47, 19, 0.4, n=44, power=2.6)
    patch(b, 41, 14.6, 0.55, n=40, power=3.0, wob=0.0, edge=0.5, color=(0.20, 0.46, 0.62), rough=0.06, coat=1.0, pattern=0)
    a = np.linspace(0, TAU, 33)
    c, s = np.cos(a), np.sin(a)
    r = (np.abs(c / 42.0) ** 3 + np.abs(s / 15.6) ** 3) ** (-1 / 3)
    ring = np.column_stack([r * c, r * s])
    for i in range(32):                                                                             # the fence: boards with a red or a blue band in turn
        p, q = ring[i], ring[i + 1]
        if 21 <= i <= 22:
            continue
        m, turn, long = (p + q) / 2, math.atan2(*(q - p)[::-1]), float(np.hypot(*(q - p))) + 0.3
        b.box((*m, 0.3), (long, 0.6, 3.3), (0.78, 0.78, 0.76), turn, rough=0.5), b.box((*m, 1.0), (long, 0.75, 0.8), (RED, BLUE)[i // 4 % 2], turn, bottom=True, rough=0.5), b.box((*m, 3.6), (long, 1.0, 0.5), WHITE, turn, **SOFT)
    posts = [(-40, -9), (-20, -16.4), (20, -16.4), (40, -9), (40, 9), (18, 16.4), (-18, 16.4), (-40, 9)]
    for i, (x, y) in enumerate(posts):
        b.bar((x, y, 0.3), (x, y, 15.5), 0.35, WOOD[1], 5), b.ball((x, y, 15.8), 0.8, WHITE, 6, **SOFT)
        if i != 1:
            string(b, (x, y, 15.2), (*posts[(i + 1) % 8], 15.2), 2.6, 7 if i == 5 else 5, r=0.48)
    for k, (r0, r1) in enumerate(((33, 9), (25, 5.5), (12, 8))):
        t = np.linspace(0.4, 5.8, 18)
        b.ribbon(np.column_stack([r0 * np.cos(t) + 3 * k, r1 * np.sin(t)]), 0.25, (0.66, 0.78, 0.86), 0.62)
    for x, y, look, c_, h_, pose, h in ((-26, -4, 0.2, RED, WHITE, "skate", 6.2), (-10, 5, 3.0, YELLOW, BLUE, "skate", 6.0), (3.5, -5.5, -0.3, BLUE, YELLOW, "skate", 5.6), (17, 3.5, 3.6, TEAL, WHITE, "up", 6.2), (29, -3, 2.7, (0.88, 0.28, 0.02), GREEN, "skate", 6.0)):
        person(b, x, y, 0.58, look, c_, h_, h, pose, n=6)
    b.box((-3, 17.2, 0.4), (13, 1.6, 9.5), WOOD[0], **SKIN_OF["log"])                                # a board with the score (two bars) behind it
    b.box((-3, 16.3, 10.0), (15, 1.2, 5.8), IRON), cap(b, -3, 16.3, 15.8, 15.6, 2.0, 1.0)
    for x, w, c_ in ((-7, 4.6, (3.0, 1.7, 0.4)), (1.4, 3.0, (3.0, 1.7, 0.4))):
        for i in range(int(w)):
            b.box((x - 1.6 + 1.3 * i, 15.6, 11.4), (0.7, 0.3, 3.2), c_, pattern=255)


def big_tree(b):
    """The high tree on the village square"""
    patch(b, 24, 19, 0.6)
    b.cylinder((0, 4, 0.5), 12.5, 1.5, STONE, 18, pattern=22), b.lathe((0, 4, 2.0), [(12.6, 0), (12.2, 0.5), (0, 0.8)], WHITE, 18, **SOFT)
    skirts = tree(b, 0, 4, 2.0, 50, 0.27, 9, 14, 0.70, 0.75)
    for i, (r, z) in enumerate(skirts[:-1]):
        n = 9 - i - (i < 2)
        for j in range(n):
            a = -math.pi / 2 + (j - n / 2 + 0.5) * math.pi * 1.25 / n + 0.1 * (i % 2)               # the balls hang where one sees them
            b.ball((r * 0.95 * math.cos(a), 4 + r * 0.95 * math.sin(a), z - 0.2), 1.15, (RED, GOLD, BLUE, (0.75, 0.75, 0.75))[(i + j) % 4], 6, rough=0.10, coat=1.0)
    way = []
    for t in np.linspace(0, 0.91, 36):                                                                 # lamps wind around it
        a, r = t * TAU * 5.5, 50 * 0.27 * (1 - 0.92 * t) * 0.90
        b.ball((r * math.cos(a), 4 + r * math.sin(a), 8.0 + 42 * t), 0.55, BULB, 4, pattern=255)
    cut(b, star(4.4), (0, 4, 55.6), 0.0, 1.0, (3.6, 2.1, 0.45), pattern=255)
    for x, y, w, h, c, e, t in ((-11, -9, 5.4, 4.4, RED, GOLD, 0.2), (-5.4, -11.2, 3.8, 3.0, (0.78, 0.76, 0.70), GREEN, -0.3), (9.5, -9.5, 4.8, 6.0, BLUE, (0.80, 0.78, 0.70), -0.2), (14.0, -7.0, 3.6, 3.0, YELLOW, RED, 0.4)):
        present(b, x, y, 0.5, w, h, c, e, t)
    person(b, 0.4, -11.6, 0.6, 1.6, GREEN, WHITE, 4.0, "up", n=6), person(b, 3.4, -11.8, 0.6, 1.7, TEAL, RED, 5.6, "wave", n=6), person(b, -17.2, -7, 0.6, 0.7, YELLOW, BLUE, 5.4, "hold", n=6)


def gate_tower(b):
    """The old gate of the village: a tower with a clock over a way through, a wall to both sides"""
    patch(b, 38, 17.5, 0.7)
    wall, s = (0.50, 0.45, 0.40), spot(b, 0, 4, 0.4)
    stone, dark = SKIN_OF["stone"], np.array(DARK)
    for v in (-7.6, 7.6):
        s.box((0, v, 0), (16, 5.8, 14), wall, **stone)
    s.box((0, 0, 14), (16, 21, 22), wall, bottom=True, **stone)
    a = np.linspace(0, math.pi, 11)
    for u in (8.05, -8.05):                                                                         # the arch
        for i in range(10):
            p, q = (4.7 * -math.cos(a[i]), 8.4 + 5.6 * math.sin(a[i])), (4.7 * -math.cos(a[i + 1]), 8.4 + 5.6 * math.sin(a[i + 1]))
            s.face([(u, *p), (u, *q), (u, q[0], 14.1), (u, p[0], 14.1)], wall, **stone)
            if u > 0:
                g = lambda e, k: (u + 0.25, 4.7 * k * -math.cos(e), 8.4 + 5.6 * k * math.sin(e))
                s.face([g(a[i], 1), g(a[i + 1], 1), g(a[i + 1], 1.24), g(a[i], 1.24)], np.array((0.66, 0.58, 0.46)) * (0.85 + 0.3 * (i % 2)))
    s.box((-7, 0, 0.0), (0.4, 10, 14), (0.44, 0.50, 0.58))
    s.box((0, 0, 35.4), (17.6, 22.6, 1.4), (0.62, 0.55, 0.44), bottom=True), s.box((0, 0, 36.8), (15.0, 20.0, 5.2), wall, **stone)
    for v in (-6.4, 0, 6.4):
        s.face([(7.8, v - 1.3, 37.6), (7.8, v + 1.3, 37.6), (7.8, v + 1.3, 40.4), (7.8, v, 41.6), (7.8, v - 1.3, 40.4)], WARM, pattern=255)
    pyramid(b, (0, 4, 42.0), 23.6, 17.0, (0.05, 0.25, 0.23), 0.0, 0.80, rough=0.6)
    pyramid(b, (0, 4, 51.6), 11.0, 8.4, WHITE, 0.0, 0.80, **SOFT)
    for x0, x1, y0, y1 in ((-11.8, 11.8, -5.4, -4.2), ):
        b.quad([(x0, 4 - 9.5, 42.0), (x1, 4 - 9.5, 42.0), (x1 * 0.80, 4 - 7.6, 45.7), (x0 * 0.80, 4 - 7.6, 45.7)], WHITE, **SOFT)
    b.bar((0, 4, 58), (0, 4, 62), 0.25, GOLD, 5, **METAL), b.ball((0, 4, 59.4), 0.9, GOLD, 7, **METAL)
    s.face([(8.2, 5.4 * math.cos(q), 27 + 5.4 * math.sin(q)) for q in np.arange(20) * TAU / 20], (0.05, 0.13, 0.32)), s.face([(8.4, 4.5 * math.cos(q), 27 + 4.5 * math.sin(q)) for q in np.arange(20) * TAU / 20], (0.80, 0.77, 0.68))
    for i in range(12):
        q = i * TAU / 12
        s.bar((8.5, 3.5 * math.cos(q), 27 + 3.5 * math.sin(q)), (8.5, 4.2 * math.cos(q), 27 + 4.2 * math.sin(q)), 0.18, IRON, 3)
    s.bar((8.6, 0, 27), (8.6, 0.6, 30.8), 0.26, IRON, 4), s.bar((8.6, 0, 27), (8.6, -2.3, 28.2), 0.32, IRON, 4)
    for e in (-1, 1):
        s.box((1, e * 21.5, 0), (5, 22, 12), np.array(wall) * 0.92, **stone)
        for i in range(5):
            s.box((2.6, e * (12.6 + 4.4 * i), 12), (1.8, 2.6, 2.6), np.array(wall) * 0.95, **stone), s.box((2.6, e * (12.6 + 4.4 * i), 14.6), (2.2, 3.0, 0.8), WHITE, taper=0.8, **SOFT)
        s.box((0, e * 21.5, 12), (3.0, 22, 0.7), WHITE, **SOFT)
        s.face([(8.3, e * 8.0 - 1.6, 24), (8.3, e * 8.0 - 1.6, 14.5), (8.3, e * 8.0, 12.8), (8.3, e * 8.0 + 1.6, 14.5), (8.3, e * 8.0 + 1.6, 24)], RED if e < 0 else BLUE, shade=0.9)
        cut(b, star(1.2), (e * 8.0, -4.5, 20.0), 0, 0.3, GOLD), lantern(b, e * 12.5, -7.5, 0.5, 11.5)
        tree(b, e * 28, -5.5 - e, 0.5, 14 + e * 3, 0.30, 5, 10)
    path(b, 0, -13, 10, 7.5)
    person(b, -2, -9, 0.7, FRONT, RED, YELLOW, 5.6, "wave", n=6), person(b, 1.7, -4, 0.7, 1.6, BLUE, WHITE, 5.4, n=6)


def ski_jump(b):
    """A high ski jump: a tower, the run that swings down, its feet, somebody on the way"""
    patch(b, 47, 13, 0.7, n=40)
    x = np.linspace(-36, 26, 17)
    t = (x + 36) / 62
    z = 52 - 47 * (1.28 * t - 0.28 * t ** 3.2) * 0.93 + 2.6 * np.clip((t - 0.86) / 0.14, 0, 1) ** 2
    s = spot(b, 0, 1.5, 0)
    s.slab(np.column_stack([x, z - 1.8]), np.column_stack([x, z]), -4.4, 4.4, BLUE, rough=0.5), s.slab(np.column_stack([x, z]), np.column_stack([x, z + 0.7]), -3.8, 3.8, WHITE, **SOFT)
    for u in (-4.6, 4.6):
        s.slab(np.column_stack([x, z + 1.6]), np.column_stack([x, z + 2.9]), u - 0.15, u + 0.15, (0.80, 0.78, 0.74), rough=0.5)
        for q, h in zip(x[::2], z[::2]):
            s.box((u, q, h - 0.4), (0.45, 0.45, 2.4), IRON)
    for u in (0.9, -0.9):
        s.slab(np.column_stack([x, z + 0.7]), np.column_stack([x, z + 0.76]), u - 0.25, u + 0.25, (0.38, 0.50, 0.66))
    for q in (-20, -7, 6):                                                                          # the feet: two posts with crosses
        h = float(np.interp(q, x, z)) - 1.8
        for u in (-3.6, 3.6):
            b.bar((q, 1.5 - u * 1.3, 0.3), (q, 1.5 - u, h), 0.75, (0.34, 0.37, 0.42), 6, **METAL)
        for i in range(max(int(h / 9), 1)):
            z0, z1 = i * 9.0 + 0.5, min(i * 9.0 + 9, h)
            b.bar((q, -3.0, z0), (q, 5.8, z1), 0.3, (0.34, 0.37, 0.42), 4, **METAL), b.bar((q, 5.8, z0), (q, -3.0, z1), 0.3, (0.34, 0.37, 0.42), 4, **METAL)
    s.box((0, -36.5, 0.3), (10, 8.6, 46), (0.46, 0.47, 0.49), taper=0.86, pattern=4, rough=0.8)      # the tower
    for h in (9, 19, 29):
        s.box((5.0 - h * 0.013, -36.5, h), (0.5, 3.0, 5.0), WARM, pattern=255)
    s.box((0, -37.5, 45.5), (13, 12.5, 1.2), IRON, bottom=True), s.box((0, -39, 46.7), (11, 9, 7.6), RED, rough=0.5, coat=0.4), s.box((0, -39, 48.4), (11.3, 9.3, 3.4), (0.05, 0.09, 0.13), rough=0.05, coat=1.0), s.box((0, -39, 54.3), (12.6, 10.6, 0.8), (0.80, 0.78, 0.74), bottom=True), s.box((0, -39, 55.1), (12.4, 10.4, 1.8), WHITE, taper=0.84, **SOFT)
    b.bar((-40, 1.5, 56), (-40, 1.5, 60.8), 0.25, IRON, 4), cut(b, [(0, 0), (5.4, -1.6), (0, -3.2)], (-39.8, 1.5, 60.6), 0, 0.12, YELLOW)
    i, (xj, zj) = 0, (-3.0, float(np.interp(-3.0, x, z)) + 0.8)                                     # the jumper, crouched
    k, slope = len(b.v), math.atan2(float(np.interp(0, x, z) - np.interp(-6, x, z)), 6)
    for v in (-0.7, 0.7):
        b.box((0.6, v, 0.0), (9.5, 0.7, 0.25), YELLOW, bottom=True)
    tube(b, [(0.4, 0, 0.3), (1.6, 0, 1.9), (-0.8, 0, 2.7)], [0.55, 0.62, 0.7], IRON, 6), tube(b, [(-0.8, 0, 2.7), (1.6, 0, 3.7), (2.4, 0, 3.6)], [0.85, 1.0, 0.7], RED, 7), b.ball((3.1, 0, 4.0), 0.85, (0.80, 0.78, 0.74), 8, coat=1.0, rough=0.2)
    for e in (-1, 1):
        b.bar((1.8, e * 0.9, 3.6), (-1.9, e * 1.1, 2.9), 0.28, RED, 5)
    for v in b.v[k:]:
        q_, s_, c_ = v["pos"][:, :3] / 32767 * b.extent, math.sin(slope), math.cos(slope)
        v["pos"][:, :3] = np.round(np.stack([xj + c_ * q_[:, 0] - s_ * q_[:, 2], 1.5 + q_[:, 1], zj + s_ * q_[:, 0] + c_ * q_[:, 2]], 1) / b.extent * 32767)
    b.ball((37, 2, 0), 8.6, WHITE, 14, squash=0.55, bumps=0.05, **SOFT), b.ball((29, 6, 0), 6, WHITE, 12, squash=0.5, bumps=0.05, **SOFT)
    tree(b, 37.5, 5, 3.6, 14, 0.30, 5, 10), tree(b, 13, 7, 0.5, 15, 0.29, 5, 10), tree(b, -26, -5.5, 0.5, 11, 0.30, 5, 10)
    fence(b, (-14, -9.5, 0.6), (18, -9.5, 0.6), 8, 3.0)
    for x0, c, h_, pose in ((-9, YELLOW, BLUE, "up"), (-4.5, RED, WHITE, "wave"), (3, GREEN, YELLOW, "stand"), (10, TEAL, RED, "up")):
        person(b, x0, -7.4, 0.6, 1.6, c, h_, 5.4, pose, n=5)


def mill(b):
    """A water mill in winter: the wheel is frozen, the stream is ice, a small bridge leads over it"""
    patch(b, 38, 18.5, 0.7)
    s, top, eave = house(b, 8, 6, 30, 19, 21, wall=(0.36, 0.045, 0.028), kind="board", rise=0.80, over=1.8, front=2.6, thick=2.8, base=9.5, beam=np.array((0.74, 0.66, 0.50)), lamps=False)
    for v in (-14.7, 14.7):
        s.box((9.3, v, 9), (1.2, 1.3, 12.4), (0.74, 0.66, 0.50))
    s.box((9.5, 0, 20.6), (0.9, 30, 1.0), (0.74, 0.66, 0.50), bottom=True), P.window(s, 9.5, 0, 32.0, 3.6, 4.2, YELLOW)
    for v in (-8.5, 8.5):
        P.window(s, 9.5, v, 11.6, 4.6, 5.0, YELLOW)
    P.window(s, 9.5, -5, 23.4, 4.4, 5.2, YELLOW), P.window(s, 9.5, 5, 23.4, 4.4, 5.2, YELLOW), door(s, 9.5, 2, 0.4, 5.0, 8.4, TEAL), chimney(b, s, -4, -7, 28, top - 1)
    c = np.array((-13.5, 1.5, 10.6))                                                                # the wheel, seen from its side
    for y in (-2.0, 2.0):
        for r in (9.4, 7.4):
            tube(b, [c + (r * math.cos(a), y, r * math.sin(a)) for a in np.linspace(0, TAU, 19)], 0.42, WOOD[1], 4, False)
        for i in range(6):
            a = i * TAU / 6 + 0.2
            b.bar(c + (0, y, 0), c + (9.4 * math.cos(a), y, 9.4 * math.sin(a)), 0.38, WOOD[1], 4)
    for i in range(14):
        a = i * TAU / 14
        d = np.array((math.cos(a), 0, math.sin(a)))
        b.quad([c + d * 7.0 + (0, -2.2, 0), c + d * 7.0 + (0, 2.2, 0), c + d * 10.2 + (0, 2.2, 0), c + d * 10.2 + (0, -2.2, 0)], WOOD[2])
        if d[2] > 0.1:
            b.box(tuple(c + d * 9.9), (2.6 * abs(d[2]) + 0.6, 4.4, 0.8), WHITE, taper=0.8, **SOFT)
        tall = b.rng.uniform(1.5, 4.0)
        b.lathe(c + d * 9.8 - (0, 1.9, tall), [(0.03, 0), (0.45, tall)], (0.45, 0.66, 0.80), 5, rough=0.1, coat=1.0)
    drum(b, c - (0, 4.0, 0), c + (0, 5.0, 0), 1.1, WOOD[0], 9, PINE), b.box((-13.5, 6.5, 0.4), (4.5, 3, 11.5), STONE, pattern=22), b.bar((-13.5, 1.5, 10.6), (-6, 1.5, 10.6), 0.8, WOOD[0], 7)
    for y in (-3.4, ):
        b.bar((-18, y, 0.5), (-13.5, y, 10.6), 0.6, WOOD[0], 5), b.bar((-9, y, 0.5), (-13.5, y, 10.6), 0.6, WOOD[0], 5)
    b.box((-27.5, 1.5, 19.6), (21, 3.6, 0.6), WOOD[1], bottom=True), b.box((-27.5, 1.5, 20.2), (21, 2.4, 0.9), (0.45, 0.66, 0.80), **SLICK)      # the channel above, full of ice
    for y in (-0.4, 3.4):
        b.box((-27.5, y, 20), (21, 0.4, 1.8), WOOD[2], bottom=True)
    for x in (-35, -25):
        b.bar((x, -0.6, 0.4), (x, 0.3, 19.8), 0.6, WOOD[1], 5), b.bar((x, 3.6, 0.4), (x, 2.8, 19.8), 0.6, WOOD[1], 5)
    for i in range(6):
        b.lathe((-17.4 + 0.25 * i, 0.2 + 0.5 * i, 19.8 - 3.2 - (i % 3)), [(0.03, 0), (0.5, 3.2 + i % 3)], (0.45, 0.66, 0.80), 5, rough=0.1, coat=1.0)
    b.ribbon([(-13.5, 6), (-14, -4), (-17, -10), (-20.5, -13), (-23.5, -15.2)], 8.0, (0.15, 0.45, 0.62), 0.76, rough=0.05, coat=1.0)
    q = np.linspace(0, math.pi, 8)
    s2 = spot(b, -19.5, -10.6, 0.4)
    s2.slab([(-8.5 * math.cos(e), 3.2 * math.sin(e)) for e in q], [(-8.5 * math.cos(e), 3.2 * math.sin(e) + 0.7) for e in q], -1.8, 1.8, WOOD[2])
    for u in (-1.7, 1.7):
        tube(b, [s2(u, -8.3 * math.cos(e), 3.2 * math.sin(e) + 3.2) for e in q[1:-1]], 0.25, PINE, 4)
        for e in q[1:-1]:
            s2.bar((u, -8.3 * math.cos(e), 3.2 * math.sin(e) + 0.4), (u, -8.3 * math.cos(e), 3.2 * math.sin(e) + 3.2), 0.2, PINE, 4)
    person(b, -19.5, -10.6, 4.3, FRONT, RED, YELLOW, 5.4, "wave"), tree(b, 31, -1, 0.5, 21, 0.27, 5, 10), tree(b, 27, -9, 0.5, 9, 0.33, 4, 10)
    for i in range(3):
        blob(b, (17 + 2.6 * (i % 2), -9 - 0.8 * i, 1.6 + 1.6 * (i == 2)), (1.7, 1.2, 1.1), (0.62, 0.50, 0.32), 0.2 * i, 8, rough=0.95)


def snow_train(b):
    """An old red engine with two coaches on rails (low)"""
    patch(b, 50, 11.8, 0.7, n=44, power=6, wob=0.015)
    y, z = 1.0, 1.9
    for x in np.linspace(-45, 45, 24):
        b.box((x, y, 0.55), (1.7, 11, 0.5), WOOD[1], rough=0.9)
    for e in (-3.2, 3.2):
        b.box((0, y + e, 1.05), (92, 0.5, 0.8), (0.42, 0.40, 0.40), **METAL)
    def wheel(x, r, e, spokes=True):
        drum(b, (x, y + e * 3.4, z + r - 0.05), (x, y + e * 4.1, z + r - 0.05), r, IRON, 12 if e < 0 else 8, RED if spokes else IRON)
        if e < 0:
            drum(b, (x, y + e * 4.0, z + r), (x, y + e * 4.35, z + r), r * 0.35, GOLD, 6)
    X = -31.0                                                                                       # the engine, it looks to the left
    b.box((X + 1, y, z + 2.6), (28, 7.4, 1.6), IRON, bottom=True), drum(b, (X - 11.5, y, z + 8.2), (X + 6, y, z + 8.2), 3.9, RED, 16, IRON, rough=0.25, coat=0.8), drum(b, (X - 12.4, y, z + 8.2), (X - 11.5, y, z + 8.2), 3.4, IRON, 14)
    for x in (-8.5, -3.0, 2.5):
        tube(b, [(X + x, y + 4.0 * math.cos(a), z + 8.2 + 4.0 * math.sin(a)) for a in np.linspace(-0.3, math.pi + 0.3, 11)], 0.22, GOLD, 4, False, **METAL)
    b.lathe((X - 8.5, y, z + 11.5), [(1.3, 0), (1.1, 3.0), (1.7, 5.4), (2.1, 6.0), (1.7, 6.2), (0, 5.6)], IRON, 12, rough=0.4), b.lathe((X - 2.4, y, z + 11.6), [(1.5, 0), (1.5, 1.2), (0.8, 2.3), (0, 2.5)], GOLD, 10, **METAL)
    b.box((X + 10, y, z + 3.6), (9, 8.6, 11.6), RED, rough=0.25, coat=0.8), vault(b, X + 10, y, z + 15.0, 11.4, 10.4, 1.6, 0.6, IRON), vault(b, X + 10, y, z + 15.5, 11.4, 10.2, 1.7, 1.4, WHITE, **SOFT)
    for e in (-1, 1):
        b.box((X + 10, y + e * 4.35, z + 9.4), (5.6, 0.2, 4.2), WARM, pattern=255), b.box((X + 10, y + e * 4.4, z + 5.0), (7.4, 0.2, 0.5), GOLD, bottom=True)
        for x in (-7, -0.5, 6):
            wheel(X + x, 2.7, e)
        wheel(X - 12, 1.6, e, False), wheel(X + 12, 1.8, e, False), b.box((X - 0.5, y + e * 4.55, z + 2.4), (14.5, 0.35, 0.7), (0.6, 0.6, 0.62), bottom=True, **METAL), b.box((X - 10.5, y + e * 3.6, z + 2.2), (4.6, 1.8, 2.4), IRON, bottom=True)
    c = [(X - 13.4, y - 4, 1.2), (X - 13.4, y + 4, 1.2), (X - 17.2, y, 1.2), (X - 13.4, y - 3, z + 4.2), (X - 13.4, y + 3, z + 4.2), (X - 15.0, y, z + 3.4)]      # the plough
    for tri in ((0, 2, 5, 3), (2, 1, 4, 5)):
        b.quad([c[i] for i in tri], (0.88, 0.50, 0.03), rough=0.4), b.box((X - 12.8, y, z + 10.6), (1.6, 1.8, 1.8), GOLD, bottom=True, **METAL)
    b.ball((X - 13.6, y, z + 11.5), 0.75, (6, 4.6, 2.4), 7, pattern=255)
    for k, (x, c_) in enumerate(((0.5, GREEN), (30.5, (0.74, 0.62, 0.40)))):                         # the coaches
        b.box((x, y, z + 2.4), (27, 8.6, 1.2), IRON, bottom=True), b.box((x, y, z + 3.6), (27, 8.8, 10.0), c_, rough=0.3, coat=0.7), b.box((x, y, z + 7.0), (27.2, 9.0, 0.5), GOLD, bottom=True), b.box((x, y, z + 12.7), (27.2, 9.0, 0.5), GOLD, bottom=True)
        vault(b, x, y, z + 13.5, 28.4, 10.0, 1.8, 0.6, IRON), vault(b, x, y, z + 14.0, 28.4, 9.8, 2.0, 1.5, WHITE, **SOFT)
        for e in (-1, 1):
            for i in range(6):
                b.box((x - 10.5 + 4.2 * i, y + e * 4.42, z + 8.0), (3.1, 0.2, 4.2), WARM if (i + k) % 5 else (0.05, 0.10, 0.14), pattern=255 if (i + k) % 5 else 0, rough=0.05)
            for dx in (-9.5, -5.5, 5.5, 9.5):
                wheel(x + dx, 1.7, e, False)
        b.box((x - 14.8, y, z + 2.6), (3.6, 1.0, 0.8), IRON, bottom=True)
        for i in range(5):                                                                          # green wreaths with red bows under the windows
            tube(b, [(x - 8.4 + 4.2 * i + 0.9 * math.cos(a), y - 4.7, z + 5.3 + 0.9 * math.sin(a)) for a in np.linspace(0, TAU, 6)], 0.3, (0.03, 0.17, 0.05) if k else (0.74, 0.70, 0.60), 4, False)
    person(b, 13, -8.6, 0.7, 1.6, BLUE, RED, 5.4, "wave", n=6), person(b, 17, -8.2, 0.7, 1.5, YELLOW, WHITE, 4.0, "up", n=6), b.box((20.5, -8, 0.6), (3.0, 1.6, 2.4), WOOD[0]), b.box((20.7, -8, 3.0), (2.2, 1.4, 1.4), TEAL)
    lantern(b, 25, -8.4, 0.5, 13), lantern(b, -9, -8.4, 0.5, 13)


def carousel(b):
    """A round-about with reindeer under a striped roof"""
    patch(b, 23, 19, 0.6, power=2.3)
    n, c = 16, (RED, (0.82, 0.78, 0.68))
    b.cylinder((0, 0, 0.5), 17, 1.0, (0.62, 0.50, 0.32), 24), b.cylinder((0, 0, 1.5), 16, 1.2, BLUE, 24), b.cylinder((0, 0, 2.7), 15.7, 0.2, WOOD[2], 24)
    b.lathe((0, 0, 2.7), [(4.4, 0), (4.0, 2), (4.0, 15), (4.8, 18)], (0.80, 0.74, 0.60), 12, rough=0.5)
    for i in range(12):
        a = i * TAU / 12
        s = P.Spot(b, 4.05 * math.cos(a), 4.05 * math.sin(a), 0, a)
        s.box((0.1, 0, 6), (0.4, 1.4, 9.0), (0.60, 0.68, 0.74) if i % 2 else GOLD, rough=0.1, metal=0.6)
    for i in range(n):
        a, e = i * TAU / n, (i + 1) * TAU / n
        o = lambda q, r, z: (r * math.cos(q), r * math.sin(q), z)
        N = np.array([(math.cos(a), math.sin(a), 1.6), (math.cos(e), math.sin(e), 1.6), (math.cos((a + e) / 2), math.sin((a + e) / 2), 1.6)])
        b.add([o(a, 18.4, 21.5), o(e, 18.4, 21.5), o((a + e) / 2, 0.6, 33.5)], N, [(0, 1, 2)], c[i % 2], rough=0.6, shade=1.0)
        b.quad([o(a, 18.4, 21.5), o(e, 18.4, 21.5), o(e, 18.4, 24.0), o(a, 18.4, 24.0)], (BLUE, GOLD)[i % 2], rough=0.4)
        b.add([o(a, 18.45, 21.6), o(e, 18.45, 21.6), o((a + e) / 2, 18.45, 19.6)], np.tile((math.cos(a), math.sin(a), 0), (3, 1)), [(0, 1, 2)], c[(i + 1) % 2])
        b.ball(o(a, 18.8, 22.8), 0.62, BULB, 4, pattern=255)
    b.lathe((0, 0, 21.4), [(18.4, 0), (4, 0.4)], (0.62, 0.42, 0.20), 16), b.lathe((0, 0, 24.0), [(18.6, 0), (18.4, 0.7), (15.8, 1.5)], WHITE, 24, **SOFT), b.lathe((0, 0, 29.6), [(6.4, 0), (4.4, 2.2), (0, 4.8)], WHITE, 12, **SOFT)
    b.bar((0, 0, 33), (0, 0, 39.5), 0.3, GOLD, 5, **METAL), cut(b, [(0, 0), (5.6, -1.7), (0, -3.4)], (0.2, 0, 39.3), 0, 0.12, BLUE)
    for i, coat in enumerate(((0.30, 0.155, 0.065), (0.72, 0.66, 0.56), (0.20, 0.10, 0.045), (0.42, 0.24, 0.11), (0.72, 0.66, 0.56), (0.24, 0.13, 0.06), (0.30, 0.155, 0.065))):
        a = -math.pi / 2 + (i - 2.5) * TAU / 7
        x, y, up = 12.2 * math.cos(a), 12.2 * math.sin(a), 4.2 + 1.5 * (i % 3)
        b.bar((x, y, 2.8), (x, y, 21.6), 0.28, GOLD, 5, **METAL)
        if math.sin(a) < 0.55:
            deer(b, x, y, up, a + math.pi / 2, 4.4, i % 2 == 0, coat, harness=(RED, BLUE)[i % 2])
        if i in (1, 3):
            person(b, x, y, up + 4.6, a + math.pi / 2, (YELLOW, GREEN)[i // 2], RED, 4.2, "sit", n=5)
    person(b, 17.5, -13.0, 0.6, 2.2, TEAL, WHITE, 5.4, "wave", n=6)


def town_row(b):
    """Three narrow old houses side by side, every one with another gable"""
    patch(b, 44, 18, 0.7, n=36)
    s, top, _ = house(b, -26, 5, 23, 20, 27, wall=(0.16, 0.30, 0.42), kind="plaster", rise=0.68, over=1.0, front=1.4, thick=2.6, beam=np.array((0.75, 0.70, 0.60)))
    for z, vs in ((16.5, (-6.4, 0, 6.4)), (26.8, (-3.6, 3.6))):
        for v in vs:
            P.window(s, 10, v, z, 3.8, 5.4, YELLOW, b.rng.random() < 0.85)
    P.window(s, 10, 0, 34.6, 3.2, 3.6, YELLOW), door(s, 10, -6, 0.4, 4.6, 8.6, YELLOW), P.window(s, 10, 3.4, 5.4, 9.0, 5.6, YELLOW)
    m = spot(b, 0, 6, 0.4)                                                                          # the middle one is the highest: a curved gable
    wall = (0.62, 0.10, 0.045)
    m.box((0, 0, 0), (20, 28, 36), wall, **SKIN_OF["plaster"]), m.box((0, 0, 0), (21, 28.6, 5), STONE, pattern=22)
    q = [(-14.4, 36), (-14.4, 38), (-11, 39), (-9.4, 42), (-8.4, 45.5), (-5.0, 46.5), (-3.8, 50), (0, 52), (3.8, 50), (5.0, 46.5), (8.4, 45.5), (9.4, 42), (11, 39), (14.4, 38), (14.4, 36)]
    cut(b, q, (0, -4.2, 0.4), 0.0, 1.6, np.array(wall) * 1.08, (0.78, 0.72, 0.60), (0, 38), **SKIN_OF["plaster"])
    for (x0, z0), (x1, z1) in zip(q[1:-1], q[2:-1]):
        if abs(x1 - x0) > 1.0:
            b.quad([(x0, -5.4, z0 + 1.2), (x1, -5.4, z1 + 1.2), (x1, -2.8, z1 + 1.2), (x0, -2.8, z0 + 1.2)], WHITE, **SOFT), b.quad([(x0, -5.4, z0 + 0.3), (x1, -5.4, z1 + 0.3), (x1, -5.4, z1 + 1.2), (x0, -5.4, z0 + 1.2)], WHITE, **SOFT)
    m.slab([(-14.6, 36), (0, 47), (14.6, 36)], [(-14.6, 38), (0, 49.5), (14.6, 38)], -11, 9.0, WHITE, **SOFT)
    for z in (14.5, 25.5, 36.2):
        m.box((10.1, 0, z), (0.9, 28.8, 0.9), (0.78, 0.72, 0.60), bottom=True), m.box((10.4, 0, z + 0.9), (1.2, 28.8, 0.45), WHITE, **SOFT)
    for z in (17, 28):
        for v in (-9, 0, 9):
            P.window(m, 10, v, z, 4.4, 6.0, (0.78, 0.72, 0.60), b.rng.random() < 0.85)
    P.window(m, 11, 0, 39.6, 4.2, 5.0, (0.78, 0.72, 0.60)), door(m, 10.4, 0, 0.4, 5.4, 9.6, GREEN)
    for v in (-9, 9):
        P.window(m, 10.4, v, 5.8, 5.6, 6.2, GREEN)
    s, top, _ = house(b, 26, 5, 22, 20, 22, wall=(0.80, 0.56, 0.22), kind="plaster", rise=0.50, over=1.4, front=2.4, thick=3.2)
    beam = np.array(DARK)
    for z in (12.6, 21.6):
        s.box((10, 0, z), (0.9, 22, 0.9), beam, bottom=True)
    for v in (-10.6, -3.6, 3.6, 10.6):
        s.box((10, v, 5), (0.8, 0.9, 17), beam)
    for e in (-1, 1):
        s.bar((10.2, e * 9.8, 13.4), (10.2, e * 4.4, 21.4), 0.35, beam, 4), P.window(s, 10, e * 7.2, 5.4, 3.8, 4.8, BLUE)
    P.window(s, 10, 0, 14.4, 4.4, 5.4, BLUE), P.window(s, 10, 0, 24.0, 4.0, 4.4, BLUE), door(s, 10, 0, 0.4, 4.8, 8.4, BLUE)
    chimney(b, s, -3, 5, 26, 38), chimney(b, m, -4, 9, 40, 53)
    for x in (-13.5, 13.5):
        lantern(b, x, -8.6, 0.5, 14)
    string(b, (-13.5, -8.6, 12.5), (13.5, -8.6, 12.5), 1.6, 12, flags=(RED, GOLD, BLUE))
    person(b, -20, -9, 0.6, 2.2, RED, WHITE, 5.5, "wave", n=6), person(b, 4.4, -9.4, 0.6, 1.8, YELLOW, GREEN, 5.4, "hold", n=6), person(b, 21, -8.6, 0.6, FRONT, TEAL, RED, 5.6, n=6), tree(b, 38.5, -5, 0.5, 12, 0.30, 5, 9)
    tree(b, -37, -6, 0.5, 9, 0.34, 4, 9)


def pieces(night=False):
    out = []
    for i, (ring, make) in enumerate(PIECES):
        b = new(100 + i)
        lamps = make(b) or []
        out.append(dict(name=make.__name__.replace("_", " "), ring=ring, b=b, lamps=lamps if night else []))
    return out


PIECES = [(0, f) for f in (snowballs, storm_lantern, skates, presents, hockey, ice_blocks, potted_fir, shovel, cocoa, little_sledge, small_snowman, cones, firewood, hare, curling, small_igloo)]
PIECES += [(1, f) for f in (fir_family, wood_place, snowmen, reindeer_sleigh, cake_stall, cocoa_stall, snowmobile, igloo_camp, skaters, ski_rack, fire_place, lamp_walk, ice_fishing, snow_fort, signpost, hockey_goal, ice_arch, feeding_place, gift_tree)]
PIECES += [(2, f) for f in (tall_chalet, inn, bakery, ski_hire, little_church, ice_castle, sledge_hill, mountain_hut, ice_garden, market_row, rink, big_tree, gate_tower, ski_jump, mill, snow_train, carousel, town_row)]
