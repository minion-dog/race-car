"""Sculpts the people of the virtual car and writes them to people.npz. Only needed when they shall look different: python bake_people.py [cell in cm]

A body is described as a field: how far is a point from the skin (negative = inside). Balls, bars and boxes that melt into each other make the body, waves in the cloth make its folds. From the field comes a net of triangles
(surface nets), with the true direction of the surface and how much sky every corner sees. All from formulas: no scan, no model of anybody else.
A person is 7.5 cm high, stands at 0, 0 and looks along +x; +y is their left. There are STEPS pictures of half a walk (the other half is the mirror image) and one who stands."""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STEPS = 4
KINDS = "walker", "guard"
rgb = lambda r, g, b: ((r / 255) ** 2.2, (g / 255) ** 2.2, (b / 255) ** 2.2)


# ---- shapes: P (n, 3) -> how far away (n)
def ball(P, c, r):
    """An egg: r = its three half widths"""
    q = (P - np.array(c)) / np.array(r)
    k = np.linalg.norm(q, axis=1)
    return (k - 1) * np.minimum.reduce(np.broadcast_to(r, 3)) if k.size == 0 else k * (k - 1) / np.maximum(np.linalg.norm(q / np.array(r), axis=1), 1e-6)


def bar(P, a, b, r0, r1=None):
    """A round bar from a to b, r0 thick at a and r1 at b"""
    a, b, r1 = np.array(a, float), np.array(b, float), r0 if r1 is None else r1
    d = b - a
    t = np.clip((P - a) @ d / max(d @ d, 1e-9), 0, 1)
    return np.linalg.norm(P - a - t[:, None] * d, axis=1) - (r0 + (r1 - r0) * t)


def box(P, c, half, r, turn=None):
    Q = P - np.array(c)
    if turn is not None:                                 # around y: + = its front goes down
        s, k = math.sin(turn), math.cos(turn)
        Q = np.stack([k * Q[:, 0] - s * Q[:, 2], Q[:, 1], s * Q[:, 0] + k * Q[:, 2]], 1)
    q = np.abs(Q) - np.array(half) + r
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - r


def melt(a, b, k):
    """Both together, with a soft join"""
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k / 4


def cut(a, b, k):
    """a without b"""
    return -melt(-a, b, k)


def melted(k, *parts):
    out = parts[0]
    for q in parts[1:]:
        out = melt(out, q, k)
    return out


# ---- the body
SKIN, LIP, WHITE, IRIS, DARK = rgb(214, 160, 126), rgb(178, 100, 88), rgb(236, 234, 230), rgb(74, 48, 30), rgb(18, 16, 18)
LOOK = dict(walker=dict(hair=rgb(52, 32, 22), top=rgb(186, 40, 36), rib=rgb(120, 22, 22), legs=rgb(46, 72, 116), shoe=rgb(232, 232, 230), sole=rgb(248, 248, 246), pack=rgb(236, 172, 30), strap=rgb(52, 48, 50)),
            guard=dict(hair=rgb(40, 30, 26), top=rgb(30, 56, 110), rib=rgb(20, 36, 74), legs=rgb(40, 42, 52), shoe=rgb(34, 32, 34), sole=rgb(16, 16, 18), vest=rgb(206, 238, 24), band=rgb(236, 238, 240), cap=rgb(24, 44, 96)))


def pose(step):
    """Where the joints are. step: 0 to 1 = one half of a walk, the left leg goes from the front to the back; None = stands"""
    j = {}
    for side, name in ((1, "l"), (-1, "r")):
        if step is None:
            swing, lift, arm = 0.10 * side, 0.0, 0.06 * side
        else:
            a = math.pi * step + (0 if side > 0 else math.pi)      # cos: + = in front
            swing, lift, arm = 0.92 * math.cos(a), max(-math.sin(a), 0.0), -0.70 * math.cos(a)
        hip = np.array([0.0, 0.36 * side, 3.92])
        foot = np.array([swing, 0.46 * side, 0.34 + 0.55 * lift + (0.30 * max(-swing, 0) if lift < 0.99 and step is not None else 0.0)])
        d = foot - hip
        far, one = np.linalg.norm(d), 1.86
        bend = math.sqrt(max(one * one - far * far / 4, 0.0))
        ahead = np.cross([0, 1.0, 0], d / far)           # the knee goes to the front
        ahead *= 1 if ahead[0] > 0 else -1
        j["hip" + name], j["foot" + name], j["knee" + name] = hip, foot, (hip + foot) / 2 + ahead * bend
        j["toe" + name] = -0.55 * max(-swing, 0) - 0.5 * lift if step is not None else 0.0      # the heel leaves the floor first
        shoulder = np.array([-0.03 + 0.10 * arm, 0.80 * side, 5.80])
        elbow = shoulder + np.array([0.62 * arm - 0.10, 0.335 * side, -1.16])
        hand = elbow + np.array([0.55 * arm + 0.42, 0.13 * side, -0.98 + 0.12 * abs(arm)])
        j["shoulder" + name], j["elbow" + name], j["hand" + name] = shoulder, elbow, hand
    return j


def wrinkles(P, deep, *waves):
    return deep * sum(np.sin(P @ np.array(w[:3]) + w[3]) for w in waves) / len(waves)


def head(P, look, kind):
    """The head by itself: face, eyes, ears, hair or cap"""
    x, y, z = P.T
    S = np.stack([x, np.abs(y), z], 1)                   # both sides are alike
    skull = ball(P, (0.02, 0, 7.02), (0.455, 0.375, 0.43))
    face = melted(0.16, skull, ball(P, (0.15, 0, 6.76), (0.30, 0.285, 0.34)), ball(P, (0.27, 0, 6.545), (0.15, 0.155, 0.115)))      # cheeks and chin
    face = melt(face, ball(S, (0.235, 0.19, 6.80), (0.13, 0.115, 0.11)), 0.10)
    face = cut(face, ball(S, (0.49, 0.155, 6.93), (0.10, 0.10, 0.062)), 0.09)      # the sockets of the eyes
    face = melt(face, bar(S, (0.420, 0.06, 7.005), (0.385, 0.235, 7.015), 0.034, 0.022), 0.06)      # brows
    face = melt(face, melt(bar(P, (0.425, 0, 6.97), (0.525, 0, 6.785), 0.030, 0.045), ball(S, (0.468, 0.045, 6.765), (0.05, 0.036, 0.034)), 0.04), 0.05)      # the nose
    neck = bar(P, (-0.08, 0, 5.95), (-0.03, 0, 6.72), 0.27, 0.235)
    face = melt(face, neck, 0.10)
    ear = cut(ball(S, (-0.02, 0.385, 6.86), (0.085, 0.045, 0.135)), ball(S, (0.0, 0.43, 6.87), (0.045, 0.03, 0.08)), 0.02)
    face = melt(face, ear, 0.03)
    lips = melted(0.012, ball(P, (0.418, 0, 6.672), (0.045, 0.115, 0.020)), ball(P, (0.416, 0, 6.632), (0.045, 0.100, 0.024)))
    parts = [(face, SKIN, 0.55), (lips, LIP, 0.45)]
    eye = ball(S, (0.352, 0.152, 6.925), (0.078, 0.078, 0.070))
    out = np.linalg.norm(S[:, 1:] - (0.150, 6.925), axis=1)
    parts += [(np.maximum(eye, out - 0.066), WHITE, 0.15), (np.maximum(eye - 0.003, out - 0.040), IRIS, 0.12), (np.maximum(eye - 0.005, out - 0.021), DARK, 0.08)]
    parts.append((bar(S, (0.452, 0.070, 7.030), (0.400, 0.245, 7.040), 0.034, 0.022), look["hair"], 0.9))
    line = 7.13 + 0.10 * np.clip(x / 0.4, -4, 1) + 0.03 * np.sin(11 * y)      # where the hair begins: high at the forehead, low at the neck
    low = np.where(x < 0.05, 6.60 + 0.55 * np.clip((x + 0.12) / 0.17, 0, 1), line)
    strands = 0.020 * np.sin(34 * y + 7 * np.sin(5 * x)) * np.sin(9 * x + 4 * z)
    hair = np.maximum(ball(P, (-0.03, 0, 7.05), (0.505, 0.425, 0.455)) + strands, (low - z) * 0.8)
    if kind == "walker":
        quiff = melt(hair, ball(P, (0.30, 0.05, 7.36), (0.20, 0.27, 0.115)) + strands, 0.10)
        parts.append((np.maximum(quiff, (z - 7.5) * 1.0), look["hair"], 0.75))
    else:
        parts.append((np.maximum(hair, z - 7.10), look["hair"], 0.8))
        cap = np.maximum(ball(P, (-0.02, 0, 7.06), (0.52, 0.44, 0.44)), 7.10 - z)
        peak = np.maximum(np.abs(z - 7.115 + 0.22 * (x - 0.35) + 0.35 * y * y) - 0.022, np.maximum((np.hypot((x - 0.42) / 0.46, y / 0.36) - 1) * 0.36, 0.25 - x))      # stands out over the eyes
        parts += [(cap, look["cap"], 0.8), (peak, look["cap"], 0.6)]
    return parts


def body(P, look, kind, step):
    """Everything below the neck"""
    j, x, y, z = pose(step), *P.T
    parts = []
    # legs
    legs = []
    for s in "lr":
        hip, knee, foot = j["hip" + s], j["knee" + s], j["foot" + s]
        shin = foot + (knee - foot) * 0.10
        leg = melted(0.12, bar(P, hip, knee, 0.42, 0.285), bar(P, knee, knee + (shin - knee) * 0.35, 0.285, 0.29), bar(P, knee + (shin - knee) * 0.35, shin, 0.29, 0.225))
        near = np.exp(-((P - knee) ** 2).sum(1) / 0.16) + 0.8 * np.exp(-((P - shin - (0, 0, 0.12)) ** 2).sum(1) / 0.07)
        legs.append(leg + near * wrinkles(P, 0.030, (3, 5, 17, 0), (-6, 4, 24, 1)) + wrinkles(P, 0.006, (2, 3, 9, 0)))
    trousers = melted(0.10, *legs, ball(P, (-0.05, 0, 4.12), (0.46, 0.64, 0.45)))
    parts.append((trousers, look["legs"], 0.9))
    for s, side in (("l", 1), ("r", -1)):                # shoes
        foot, turn = j["foot" + s], j["toe" + s]
        c, d = math.cos(turn), -math.sin(turn)
        at = lambda a, b: foot + (c * a - d * b, 0.03 * side * (a > 0.3), d * a + c * b)
        Q = P - foot
        F = np.stack([c * Q[:, 0] + d * Q[:, 2], Q[:, 1], -d * Q[:, 0] + c * Q[:, 2]], 1)
        sole = np.maximum(melted(0.10, ball(F, (0.52, 0.03 * side, -0.26), (0.40, 0.255, 0.30)), ball(F, (-0.02, 0, -0.26), (0.30, 0.215, 0.30))), np.maximum(F[:, 2] + 0.215, -0.34 - F[:, 2]))
        shoe = np.maximum(melted(0.14, ball(F, (0.50, 0.03 * side, -0.20), (0.385, 0.235, 0.20)), bar(F, (-0.02, 0, -0.12), (0.02, 0, 0.13), 0.215, 0.20), ball(F, (0.22, 0.01 * side, -0.06), (0.28, 0.19, 0.17))), -0.22 - F[:, 2])
        parts += [(sole, look["sole"], 0.7), (shoe, look["shoe"], 0.55)]
    # jacket
    chest = melted(0.30, ball(P, (0.0, 0, 5.35), (0.46, 0.76, 0.72)), ball(P, (-0.01, 0, 4.55), (0.43, 0.62, 0.62)), ball(P, (-0.02, 0, 4.20), (0.475, 0.665, 0.32)), bar(P, j["shoulderl"], j["shoulderr"], 0.27))
    chest = np.maximum(chest, 3.98 - z)
    fold = np.exp(-((z - 4.55) / 0.35) ** 2)
    chest = chest + fold * wrinkles(P, 0.030, (2, 5, 15, 0), (4, -6, 21, 2)) + wrinkles(P, 0.010, (3, 4, 6, 1), (-2, 5, -7, 0))
    arms = []
    for s in "lr":
        a, b, c = j["shoulder" + s], j["elbow" + s], j["hand" + s]
        wrist = b + (c - b) * 0.88
        arm = melted(0.10, bar(P, a, b, 0.285, 0.225), bar(P, b, wrist, 0.225, 0.175))
        near = np.exp(-((P - b) ** 2).sum(1) / 0.13) + 0.7 * np.exp(-((P - wrist) ** 2).sum(1) / 0.06)
        arms.append(arm + near * wrinkles(P, 0.028, (6, 4, 20, 0), (-9, 5, 14, 1)))
        cuff = bar(P, b + (c - b) * 0.82, wrist, 0.185, 0.175)
        parts.append((cuff, look["rib"], 0.95))
        d = (c - b) / np.linalg.norm(c - b)              # the hand: palm, four fingers a little bent, thumb
        side = 1 if s == "l" else -1
        front = np.array([1.0, 0, 0]) - d * d[0]
        front /= np.linalg.norm(front)
        out = np.cross(d, front) * side
        palm = c + d * 0.10
        T = P - palm
        flat = ball(np.stack([T @ d, T @ front, T @ out], 1), (0, 0, 0), (0.17, 0.135, 0.075))
        fingers = []
        for k in range(4):
            root = palm + d * 0.12 + front * (0.095 - 0.063 * k)
            mid = root + d * (0.13 - 0.012 * abs(k - 1)) - out * 0.03 * -1
            tip = mid + d * 0.09 - out * 0.075
            fingers += [bar(P, root, mid, 0.036, 0.033), bar(P, mid, tip, 0.033, 0.027)]
        thumb = melt(bar(P, palm + front * 0.09 - d * 0.06, palm + front * 0.19 + d * 0.06, 0.042, 0.036), bar(P, palm + front * 0.19 + d * 0.06, palm + front * 0.19 + d * 0.16, 0.036, 0.028), 0.02)
        parts.append((melted(0.025, flat, bar(P, b + (c - b) * 0.85, palm, 0.10, 0.085), thumb, *fingers), SKIN, 0.55))
    jacket = melted(0.13, chest, *arms)
    parts.append((jacket, look["top"], 0.85))
    parts.append((np.maximum(np.maximum(chest - 0.012, z - 4.14), 3.96 - z) + 0.004 * np.sin(40 * y), look["rib"], 0.95))      # the hem
    collar = np.maximum(np.abs(bar(P, (-0.07, 0, 5.95), (-0.02, 0, 6.35), 0.36, 0.33)) - 0.035, np.maximum(z - 6.30 - 0.15 * np.clip(-x, -1, 0.3) + 0.30 * np.clip(x, 0, 0.4), 5.85 - z))
    parts.append((collar, look["rib"] if kind == "walker" else look["top"], 0.9))
    if kind == "walker":
        zip_ = np.maximum(jacket - 0.014, np.maximum(np.abs(y) - 0.022, np.maximum(4.0 - z, np.maximum(z - 6.0, -x))))
        parts.append((zip_, (0.55, 0.55, 0.57), 0.35))
        S = np.stack([x, np.abs(y), z], 1)
        pocket = np.maximum(jacket - 0.010, np.abs((S[:, 1] - 0.42) * 0.9 + (z - 4.55) * 0.45) - 0.014)
        parts.append((np.maximum(pocket, np.maximum(np.abs(z - 4.55) - 0.20, -x)), look["rib"], 0.9))
        hood = np.maximum(ball(P, (-0.36, 0, 5.98), (0.25, 0.47, 0.27)), -ball(P, (-0.26, 0, 6.16), (0.20, 0.33, 0.20)))
        parts.append((hood, look["top"], 0.85))
        pack = melted(0.10, box(P, (-0.78, 0, 5.02), (0.30, 0.52, 0.74), 0.20), box(P, (-1.02, 0, 4.74), (0.17, 0.40, 0.34), 0.12)) + wrinkles(P, 0.010, (4, 6, 5, 0), (3, -5, 9, 1))
        parts.append((pack, look["pack"], 0.8))
        parts.append((np.maximum(np.abs(pack) - 0.012, np.abs(z - 5.38 + 0.05 * np.cos(3 * y)) - 0.018), look["strap"], 0.5))
        strap = np.maximum(jacket - 0.045, np.maximum(np.abs(S[:, 1] - 0.47 - 0.05 * (z - 5.2)) - 0.075, 4.45 - z))
        parts.append((np.maximum(strap, -(x + 0.55)), look["strap"], 0.8))
    else:
        S = np.stack([x, np.abs(y), z], 1)
        vest = np.maximum(chest - 0.055, np.maximum(4.10 - z, np.maximum(S[:, 1] - 0.70 - 0.10 * np.clip(5.2 - z, 0, 1), z - 6.05)))
        vest = np.maximum(vest, -np.maximum(np.abs(y) - 0.02 - 0.30 * np.clip(z - 5.35, 0, 1), -x))      # open at the front, with a V at the neck
        parts.append((vest, look["vest"], 0.75))
        for a, b in ((4.42, 4.62), (4.92, 5.12)):        # bright stripes around it, and two over the shoulders
            parts.append((np.maximum(vest - 0.010, np.maximum(a - z, z - b)), look["band"], 0.25))
        parts.append((np.maximum(vest - 0.010, np.maximum(np.abs(S[:, 1] - 0.46) - 0.085, 5.10 - z)), look["band"], 0.25))
    return parts


def field(parts):
    d = np.stack([q[0] for q in parts])
    k = d.argmin(0)
    return d[k, np.arange(d.shape[1])], k


# ---- from the field to triangles
def net(f, lo, hi, cell):
    """Surface nets: one corner in every cell through which the skin goes, then moved exactly onto the skin"""
    n = [int(math.ceil((b - a) / cell)) + 1 for a, b in zip(lo, hi)]
    axes = [a + cell * np.arange(k) for a, k in zip(lo, n)]
    D = np.empty(n, np.float32)
    for i in range(0, n[0], 8):                          # in slices: that needs less memory
        G = np.stack(np.meshgrid(axes[0][i:i + 8], axes[1], axes[2], indexing="ij"), -1).reshape(-1, 3)
        D[i:i + 8] = f(G)[0].reshape(-1, n[1], n[2])
    inside = D < 0
    corners = np.stack([inside[i:n[0] - 1 + i, j:n[1] - 1 + j, k:n[2] - 1 + k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    some = corners.any(0) & ~corners.all(0)
    index = np.full(some.shape, -1, np.int64)
    C = np.argwhere(some)
    index[some] = np.arange(len(C))
    total, count = np.zeros((len(C), 3)), np.zeros(len(C))
    for axis in range(3):                                # where the edges of the cell are crossed
        for u in (0, 1):
            for v in (0, 1):
                a = C.copy()
                p, q = [k for k in range(3) if k != axis]
                a[:, p] += u
                a[:, q] += v
                b = a.copy()
                b[:, axis] += 1
                da, db = D[tuple(a.T)], D[tuple(b.T)]
                hit = (da < 0) != (db < 0)
                t = np.where(hit, da / np.where(hit, da - db, 1), 0)
                X = a.astype(float)
                X[:, axis] += t
                total += X * hit[:, None]
                count += hit
    P = np.array(lo) + cell * total / count[:, None]
    faces = []
    for axis in range(3):                                # a square around every edge that goes through the skin
        p, q = (axis + 1) % 3, (axis + 2) % 3
        A = np.argwhere(np.diff(inside, axis=axis))
        A = A[(A[:, p] > 0) & (A[:, q] > 0) & (A[:, p] < n[p] - 1) & (A[:, q] < n[q] - 1)]
        out = inside[tuple(A.T)]
        square = []
        for u, v in ((1, 1), (0, 1), (0, 0), (1, 0)):
            B = A.copy()
            B[:, p] -= u
            B[:, q] -= v
            square.append(index[tuple(B.T)])
        square = np.stack(square, 1)
        square[~out] = square[~out][:, ::-1]
        faces += [square[:, [0, 1, 2]], square[:, [0, 2, 3]]]
    I = np.concatenate(faces)
    I = I[(I >= 0).all(1)]
    for _ in range(3):
        N, d = slope(f, P, 0.4 * cell)
        P = P - N * np.clip(d, -0.5 * cell, 0.5 * cell)[:, None]
    return P, I


def slope(f, P, e):
    N = np.stack([f(P + e * q)[0] - f(P - e * q)[0] for q in np.eye(3)], 1)
    return N / (np.linalg.norm(N, axis=1)[:, None] + 1e-9), f(P)[0]


def sky(f, P, N):
    """How much of the sky a corner sees (0 to 1): how fast the skin goes away when one leaves it"""
    out = np.ones(len(P))
    for far, much in ((0.05, 0.9), (0.12, 0.8), (0.28, 0.7), (0.6, 0.45)):
        out *= 1 - much * np.clip(1 - f(P + far * N)[0] / far, 0, 1)
    return np.clip(out, 0.12, 1)


def person(kind, step, cell):
    look = LOOK[kind]
    both = []
    for f, lo, hi, k in ((lambda P: field(body(P, look, kind, step)), (-1.8, -1.75, -0.12), (1.8, 1.75, 6.5), cell), (lambda P: field(head(P, look, kind)), (-0.75, -0.6, 6.12), (1.0, 0.6, 7.62), 0.45 * cell)):
        P, I = net(f, lo, hi, k)
        N, _ = slope(f, P, 0.35 * k)
        which = f(P)[1]
        parts = body(P[:1], look, kind, step) if k == cell else head(P[:1], look, kind)
        both.append((P, N, I, np.array([q[1] for q in parts])[which], np.array([q[2] for q in parts])[which], sky(f, P, N)))
    at = len(both[0][0])
    P, N, C, R, S = (np.concatenate([q[i] for q in both]) for i in (0, 1, 3, 4, 5))
    P[:, 2] = np.maximum(P[:, 2] - P[:, 2].min(), 0)
    P[:, 2] *= 7.5 / P[:, 2].max()
    return P, N, np.concatenate([both[0][2], both[1][2] + at]), C, R, S


def main(cell=0.05, only=None):
    out = {}
    for kind in KINDS:
        for k in range(STEPS + 1):
            if only is not None and (kind, k) not in only:
                continue
            P, N, I, C, R, S = person(kind, None if k == STEPS else k / STEPS, cell)
            name = "%s_%d_" % (kind, k)
            out.update({name + "p": np.round(P / 9.0 * 32767).astype("<i2"), name + "n": np.round(N * 127).astype("i1"), name + "i": I.astype("<u4" if len(P) > 65535 else "<u2"),
                        name + "c": np.round(np.sqrt(C) * 255).astype("u1"), name + "r": np.round(R * 255).astype("u1"), name + "s": np.round(S * 255).astype("u1")})
            print(name, len(P), "corners", len(I), "triangles, wide %.2f" % np.ptp(P[:, 1]), flush=True)
    return out


if __name__ == "__main__":
    np.savez_compressed(HERE / "people.npz", **main(float(sys.argv[1]) if len(sys.argv) > 1 else 0.05))