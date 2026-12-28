"""Makes wheels.npz, the pictures for wheels.py: python bake_wheels.py (some minutes; only needed when the wheel shall look different).

A front wheel of blue glass, seen from behind and above, worked out ray by ray: every ray adds up all the surfaces it goes through, so everything inside is seen (x-ray).
Unit = radius of the tyre. The wheel is made of rings (cones round the axle), flat plates and bars"""
import math
from pathlib import Path

import numpy as np

from wheels import MOST

HALF = 0.37                                                          # half its width
TRACK = 2.27                                                         # from the middle of the car to the middle of a wheel, as on the real car
EYE, FAR, ZOOM, SKY = 6.0, 6.2, 305.0, 377.0                         # height of the eye, how far behind the wheels, size, row of the horizon in the window
TYRE = [(-.29, .66), (-.355, .74), (-.37, .83), (-.345, .92), (-.29, .975), (-.20, .995), (0, 1.0), (.20, .995), (.29, .975), (.345, .92), (.37, .83), (.355, .74), (.29, .66)]
RIM = [(-.31, .68), (-.31, .63), (-.26, .60), (-.12, .55), (.14, .55), (.27, .60), (.31, .63), (.31, .68)]
HUB = [(-.16, .0), (-.16, .13), (.20, .13), (.24, .09), (.24, .0)]
DISC = [(-.10, .15), (-.10, .43), (-.05, .43), (-.05, .15)]


def rings(line, O, D):
    """Where the rays go through a line turned round the axle: [(distance, place, normal, part of the line)]"""
    out = []
    for n, ((x0, r0), (x1, r1)) in enumerate(zip(line[:-1], line[1:])):
        if abs(x1 - x0) < 1e-6:                                      # a flat ring
            t = (x0 - O[0]) / np.where(np.abs(D[..., 0]) < 1e-9, 1e-9, D[..., 0])
            P = O + t[..., None] * D
            r = np.hypot(P[..., 1], P[..., 2])
            ok = (r >= min(r0, r1)) & (r <= max(r0, r1))
            N = np.zeros_like(P)
            N[..., 0] = 1
            out.append((np.where(ok, t, np.nan), P, N, n))
            continue
        m = (r1 - r0) / (x1 - x0)
        c = r0 + m * (O[0] - x0)
        A = D[..., 1] ** 2 + D[..., 2] ** 2 - (m * D[..., 0]) ** 2
        B = O[1] * D[..., 1] + O[2] * D[..., 2] - c * m * D[..., 0]
        C = O[1] ** 2 + O[2] ** 2 - c * c
        q = B * B - A * C
        root = np.sqrt(np.maximum(q, 0))
        for sign in (-1, 1):
            t = (-B + sign * root) / A
            P = O + t[..., None] * D
            ok = (q > 0) & (P[..., 0] >= min(x0, x1)) & (P[..., 0] < max(x0, x1)) & (t > 0)
            r = np.maximum(np.hypot(P[..., 1], P[..., 2]), 1e-6)
            N = np.stack([np.full_like(r, -m), P[..., 1] / r, P[..., 2] / r], -1) / math.sqrt(1 + m * m)
            out.append((np.where(ok, t, np.nan), P, N, n))
    return out


def bar(O, D, low, high, turn):
    """A bar (box) that is turned round the axle: first and last surface"""
    c, s = math.cos(turn), math.sin(turn)
    M = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    o, d = M @ O, D @ M.T
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    a, b = (np.array(low) - o) / d, (np.array(high) - o) / d
    near, far = np.minimum(a, b), np.maximum(a, b)
    t0, t1 = near.max(-1), far.min(-1)
    out = []
    for t, axis in ((t0, near.argmax(-1)), (t1, far.argmin(-1))):
        N = np.eye(3)[axis] @ M
        out.append((np.where(t1 > t0, t, np.nan), o, N, 0))
    return out


def wheel(degrees, side, rows, cols, spin=0.0):
    """Glass over these rows and columns of the window (degrees: + = left; side -1 left wheel, 1 right wheel): colour (BGR, 0 to 1), how much it covers"""
    a = math.radians(degrees)
    X, Y = np.meshgrid(cols, rows)
    d = np.stack([(X - 640) / ZOOM, -(Y - SKY) / ZOOM, np.ones_like(X)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    M = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])      # its own system: along the axle to the right, up, ahead
    if side < 0:
        flip = np.diag([-1.0, 1, 1])                                 # the outer side of the rim is always the outer side of the car
    else:
        flip = np.eye(3)
    M = flip @ M
    O, D = M @ (np.array([0, EYE, -FAR]) - np.array([side * TRACK, 1.0, 0])), d @ M.T
    thick, light, dark = (np.zeros(X.shape) for _ in range(3))
    sun = M @ (np.array([-.35, .85, -.40]) / np.linalg.norm([-.35, .85, -.40]))
    half = sun - D
    half /= np.linalg.norm(half, axis=-1, keepdims=True)

    def add(hits, base, rim, power, shine=0.0, tread=False):
        nonlocal thick, light, dark
        for t, P, N, n in hits:
            ok = ~np.isnan(t)
            if not ok.any():
                continue
            see = np.abs((N * D).sum(-1))
            glass = base + rim * (1 - np.clip(see, 0, 1)) ** power
            front = (N * D).sum(-1) < 0 if tread else np.ones_like(ok)      # surfaces that look at the eye count more than those behind
            glass = np.where(front, glass, 0.45 * glass)
            if tread:
                x, phi = P[..., 0], np.arctan2(P[..., 1], P[..., 2]) + spin
                r = np.hypot(P[..., 1], P[..., 2])
                groove = np.zeros_like(x)
                for g in (-.13, 0.0, .13):
                    groove = np.maximum(groove, np.exp(-((x - g) / .013) ** 2))
                k = phi / (2 * math.pi) * 38 + np.abs(x) * 5.5                  # slanted cuts, an arrow pattern
                cuts = np.exp(-((k - np.round(k)) / .085) ** 2) * (np.abs(x) > .035) * (np.abs(np.abs(x) - .13) > .02) * (np.abs(x) < .345)
                groove = np.where(r > .90, np.maximum(groove, .85 * cuts), 0)
                dark = dark + np.where(ok, groove * np.where(front, 1.0, .22), 0)
            thick = thick + np.where(ok, glass, 0)
            if shine:
                light = light + np.where(ok, shine * np.clip((N * half).sum(-1) * np.sign(-(N * D).sum(-1)), 0, 1) ** 40, 0)

    add(rings(TYRE, O, D), .20, 1.15, 2.6, .35, True)
    add(rings(RIM, O, D), .09, 1.25, 2.4, .30)
    add(rings(DISC, O, D), .17, .9, 2.4, .12)
    add(rings(HUB, O, D), .16, .9, 2.0, .4)
    for i in range(5):                                               # five double spokes on the outer side
        for lean in (-.13, .13):
            add(bar(O, D, (.13, .10, -.030), (.20, .60, .030), 2 * math.pi * i / 5 - spin + lean), .26, .75, 2.0, .10)
    for u in np.linspace(-.42, .42, 5):                              # the brake caliper: stays where it is when the wheel rolls
        add(bar(O, D, (-.17, .31, -.05), (.02, .49, .05), math.pi / 2 + .25 + u), .07, .3, 2.0, .1)
    cover = 1 - np.exp(-1.9 * thick)
    deep, blue, pale = np.array([.42, .15, .02]), np.array([.95, .46, .08]), np.array([1.0, .88, .62])
    k = np.clip((thick - .55) / 2.0, 0, 1)[..., None]
    color = blue * (1 - k) + pale * k
    g = np.clip(.62 * dark, 0, .8)[..., None]
    color = color * (1 - g) + deep * g
    cover = np.clip(cover + .45 * np.clip(dark, 0, 1) * (cover > 0), 0, .97)
    h = np.clip(light, 0, 1)[..., None]
    return color * (1 - h) + h, np.clip(cover + .6 * h[..., 0], 0, 1)


def shadow(x, y):
    """So much light the shadow under the right wheel leaves"""
    cx, ground, left = 640 + TRACK * ZOOM / FAR, SKY + ZOOM * EYE / FAR, 1.0
    for wide, high, much in ((34, 13, .42), (20, 7, .30)):
        left = left * (1 - much * np.exp(-((x - cx) / wide) ** 2 - ((y - ground + 4) / high) ** 2))
    return left


def picture(degrees, fine=3):
    """The right wheel with its shadow (0 to 255): colour times cover, and how much it covers; and its first row and column in the window"""
    cx = 640 + TRACK * ZOOM / FAR
    r0, r1, c0, c1 = 540, 714, int(cx) - 70, int(cx) + 70
    color, cover = wheel(degrees, 1, r0 + (np.arange((r1 - r0) * fine) + .5) / fine, c0 + (np.arange((c1 - c0) * fine) + .5) / fine)
    small = lambda q: q.reshape(r1 - r0, fine, c1 - c0, fine, -1).mean((1, 3))
    return done(small(color * cover[..., None]), small(cover), r0, c0), (r0, c0)


def done(P, A, r0, c0):
    y, x = np.mgrid[r0:r0 + P.shape[0], c0:c0 + P.shape[1]]
    return np.round(np.clip(np.concatenate([P, 1 - (1 - A) * shadow(x, y)[..., None]], 2), 0, 1) * 255).astype(np.uint8)


if __name__ == "__main__":
    made = [picture(q) for q in range(-MOST, MOST + 1)]
    np.savez_compressed(Path(__file__).resolve().parent / "wheels.npz", wheel=np.stack([q[0] for q in made]), at=np.array(made[0][1]))
