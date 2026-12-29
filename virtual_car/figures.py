"""The cone and the people as solid things for the 3D world (chosen by the student on 29 Dec 2026), for traffic.py. They are as wide and as high as traffic.THINGS says. They stand at 0, 0 and look along +x; everything in cm.
The people are sculpted by bake_people.py and lie in people.npz."""
from functools import lru_cache
from pathlib import Path

import numpy as np

import build3d

STEPS = 4                                                # so many pictures has one step; the next step, with the other leg, is the mirror image
KINDS = "walker", "guard"                                # somebody with a school bag, a guard in a bright vest
STRIDE = 1.84                                            # one step takes them so far (cm)


def lin(r, g, b):
    """A colour of a picture as light"""
    return tuple((q / 255) ** 2.2 for q in (r, g, b))


ORANGE, WHITE, RUBBER = lin(240, 74, 22), lin(245, 245, 240), lin(28, 28, 32)


def cone():
    """A road cone: black foot, orange, two white bands"""
    b = build3d.Builder(9.0)
    b.box((0, 0, 0), (1.6, 1.6, 0.16), RUBBER, taper=0.95, rough=0.9)
    b.lathe((0, 0, 0.16), [(0.66, 0), (0.66, 0.05), (0.57, 0.12)], ORANGE, 32, rough=0.5)
    r = lambda z: 0.57 - 0.42 * (z - 0.28) / 1.66
    for a, c, color, more in ((0.28, 0.68, ORANGE, 0), (0.68, 1.02, WHITE, 0.012), (1.02, 1.30, ORANGE, 0), (1.30, 1.56, WHITE, 0.012), (1.56, 1.94, ORANGE, 0)):
        b.lathe((0, 0, 0), [(r(a) + more, a), (r(c) + more, c)], color, 32, rough=0.3 if more else 0.5, coat=0.7 if more else 0.2)
    b.lathe((0, 0, 0), [(r(1.94), 1.94), (r(1.94) - 0.03, 2.0), (0.07, 2.0), (0.07, 1.9)], ORANGE, 24, rough=0.5)
    return b.mesh()


@lru_cache(1)
def baked():
    with np.load(Path(__file__).resolve().parent / "people.npz") as z:
        return dict(z)


@lru_cache(32)
def person(kind, pose=None):
    """pose: None = stands; 0 to 2 * STEPS - 1 = the pictures of two steps"""
    other = pose is not None and pose >= STEPS
    q = {k: baked()["%s_%d_%s" % (kind, STEPS if pose is None else pose % STEPS, k)] for k in "pnicrs"}
    P, N, I = q["p"] / 32767 * 9.0, q["n"] / 127.0, q["i"].astype(np.int64)
    if other:
        P, N, I = P * (1, -1, 1), N * (1, -1, 1), I[:, ::-1]
    b = build3d.Builder(9.0)
    b.add(P, N, I, (q["c"] / 255.0) ** 2, shade=q["s"] / 255.0)
    b.v[0]["stuff"][:, 0] = q["r"]
    return b.mesh()


def pose_after(way):
    """The picture that belongs to so many cm of walking"""
    return int(way / STRIDE * STEPS) % (2 * STEPS)
