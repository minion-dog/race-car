"""What stands between the paper and the far houses of a place outside: small things at the edge, then stalls, trees and little parks, then whole houses.

Every place has its own pieces (close_<name>.py builds them, bake.py keeps them in places/close_<name>.npz). Here they are set around a board: the paper of every board has
another size, so the rows are laid around it anew. The same board in the same place always gets the same surroundings. Everything in cm, the middle of the paper is 0, 0."""
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from build3d import VERTEX

CELL, WIDE = 2.5, 300.0                                            # the map of what is taken: size of a field, and how far it reaches to every side
N = int(2 * WIDE / CELL)
#        between paper and front (cm), how many at most, gap between neighbours, how much they may turn (rad)
ROWS = [(0, (4, 20), 16, (16, 46), 3.14), (1, (27, 46), 16, (12, 40), 0.35), (1, (52, 74), 12, (24, 60), 0.35), (2, (84, 100), 14, (14, 74), 0.05), (2, (142, 166), 14, (8, 60), 0.05)]
FAR = 262.0                                                        # nothing reaches further out: there the place itself begins


@lru_cache(None)
def pieces(name, night):
    """The pieces of a place, or None when it has none"""
    file = Path(__file__).resolve().parent / "places" / ("close_" + name + ("_night" if night else "") + ".npz")
    if not file.exists():
        return None
    try:
        with np.load(file, allow_pickle=False) as d:
            q = {k: d[k] for k in d.files}
        q["v"] = q["v"].view(VERTEX).reshape(-1)
        return q
    except Exception as e:                                         # without them the place is only emptier
        print("The things around the board in %s cannot be read (%s: %s)" % (name, type(e).__name__, e))
        return None


def fields(at, turn, half, more=0.0):
    """The fields of the map under a rectangle; None when it reaches over the edge"""
    c, s = math.cos(turn), math.sin(turn)
    a, b = half[0] + more, half[1] + more
    u, v = np.meshgrid(np.linspace(-a, a, int(2 * a / CELL * 1.5) + 2), np.linspace(-b, b, int(2 * b / CELL * 1.5) + 2))
    x, y = ((at[0] + c * u - s * v + WIDE) / CELL).astype(int).ravel(), ((at[1] + s * u + c * v + WIDE) / CELL).astype(int).ravel()
    return None if x.min() < 0 or y.min() < 0 or x.max() >= N or y.max() >= N else (y, x)


def lay_out(half, q, seed):
    """[(piece, x, y, turn)]: rows around a paper that reaches half[0], half[1] from the middle. A piece looks to its own -y, that side is turned to the paper"""
    rng, taken, out, used = np.random.default_rng(seed), q["taken"].copy(), [], np.zeros(len(q["ring"]), int)
    taken[fields((0, 0), 0, half, 3)] = True

    def near(k, side, far, u):
        """Twins do not stand close to each other: a penalty when one like it is within 2 m"""
        x, y = ((u, far), (far, u), (u, -far), (-far, u))[side]
        return 3 * sum(1 for j, px, py, _ in out if j == k and math.hypot(px - x, py - y) < 200)

    for ring, off, most, gap, loose in ROWS:
        mine = np.flatnonzero(q["ring"] == ring)
        n = 0
        if not len(mine):
            continue
        for side in rng.permutation(4):
            along, deep = (half[0], half[1]) if side % 2 == 0 else (half[1], half[0])
            reach = min(along + off[1] * 1.0, FAR - 12)
            u = -reach + rng.uniform(0, gap[1] * 0.6)
            while u < reach and n < most:
                order = sorted(mine, key=lambda k: (used[k] + near(k, side, deep + off[0], u) + rng.uniform(0, 0.9)))
                for k in order[:5]:
                    a, b = q["half"][k]
                    out_ = deep + rng.uniform(*off) + b
                    if side < 2:
                        turn, p = (0.0, (u + a, out_)) if side == 0 else (-math.pi / 2, (out_, u + a))
                    else:
                        turn, p = (math.pi, (u + a, -out_)) if side == 2 else (math.pi / 2, (-out_, u + a))
                    turn += rng.uniform(-loose, loose)
                    if max(abs(p[0]) + a, abs(p[1]) + b) > FAR and ring:
                        continue
                    if any(q["high"][k] > high and abs((math.degrees(math.atan2(p[1], p[0])) - way + 180) % 360 - 180) < wide for way, wide, high in q["views"]):
                        continue
                    f = fields(p, turn, (a, b), 1.5 if ring == 0 else 3.0)
                    if f is None or taken[f].any():
                        continue
                    taken[f] = True
                    out.append((int(k), float(p[0]), float(p[1]), turn))
                    used[k] += 1
                    n += 1
                    u += 2 * a + rng.uniform(*gap)
                    break
                else:
                    u += 9.0
    return out


def crowd(half, name, night, seed):
    """Everything around one board as one mesh: dict(v, i, unit, lie = [(x, y, turn, half a, half b, height)], lamps = [(x, y, radius, color)]), or None"""
    q = pieces(name, night)
    if q is None:
        return None
    V, I, n, lie, lamps, unit = [], [], 0, [], [], WIDE + 60.0
    for k, x, y, turn in sorted(lay_out(half, q, seed), key=lambda p: math.hypot(p[1], p[2])):          # near ones first: the card need not paint what they hide
        a, b, c, d = q["first"][k], q["first"][k + 1], q["order"][k], q["order"][k + 1]
        v, co, si = q["v"][a:b].copy(), math.cos(turn), math.sin(turn)
        p, m = v["pos"][:, :3].astype(np.float32) * (float(q["unit"]) / 32767), v["normal"][:, :3].astype(np.float32)
        v["pos"][:, 0] = np.round((x + co * p[:, 0] - si * p[:, 1]) / unit * 32767)
        v["pos"][:, 1] = np.round((y + si * p[:, 0] + co * p[:, 1]) / unit * 32767)
        v["pos"][:, 2] = np.round(p[:, 2] / unit * 32767)
        v["normal"][:, 0], v["normal"][:, 1] = np.round(co * m[:, 0] - si * m[:, 1]), np.round(si * m[:, 0] + co * m[:, 1])
        V.append(v)
        I.append(q["i"][c:d].astype(np.uint32) + n)
        n += len(v)
        lie.append((x, y, turn, *q["half"][k], float(q["high"][k])))
        for j, px, py, r, *color in q["lamps"]:
            if int(j) == k:
                lamps.append((x + co * px - si * py, y + si * px + co * py, r, color))
    return dict(v=np.concatenate(V), i=np.concatenate(I), unit=unit, lie=lie, lamps=lamps) if V else None


def keep(name, night, near, made, free=None, views=()):
    """bake.py: the pieces of a place as a file. near = the mesh of the place itself (what it stands on is taken), made = [dict(name, ring, b = Builder, lamps)], free(x, y) = where the ground carries something,
    views = [(direction, degrees to each side, cm)]: nothing higher than that may stand there, because something fine is seen behind"""
    v, i, size = near
    P = v["pos"][:, :3].astype(float) / 32767 * size
    T = P[i.reshape(-1, 3)]
    T = T[(T[:, :, 2].max(1) > 1.2) & (T[:, :, 2].min(1) < 45) & (np.ptp(T[:, :, :2], axis=1).max(1) < 260) & (np.abs(T[:, :, :2]).min(1).max(1) < WIDE)]
    taken = np.zeros((N, N), bool)
    for a in np.linspace(0, 1, 25):
        for b in np.linspace(0, 1 - a, 1 + int(round(24 * (1 - a)))):
            q = ((T[:, 0, :2] * a + T[:, 1, :2] * b + T[:, 2, :2] * (1 - a - b) + WIDE) / CELL).astype(int)
            q = q[((q >= 0) & (q < N)).all(1)]
            taken[q[:, 1], q[:, 0]] = True
    if free is not None:
        y, x = (np.mgrid[0:N, 0:N] + 0.5) * CELL - WIDE
        taken |= ~np.asarray(free(x, y), bool)
    V, I, first, order, half, high, lamps, unit = [], [], [0], [0], [], [], [], 120.0
    for k, m in enumerate(made):
        v, i, size = m["b"].mesh()
        v, p = v.copy(), v["pos"][:, :3].astype(float) / 32767 * size
        lo, hi = p.min(0), p.max(0)
        p[:, :2] -= (lo[:2] + hi[:2]) / 2                           # its middle is the middle of what it covers
        assert np.abs(p).max() <= unit, (m["name"], "is too large", np.abs(p).max())
        v["pos"][:, :3] = np.round(p / unit * 32767)
        V.append(v)
        I.append(i)
        first.append(first[-1] + len(v))
        order.append(order[-1] + len(i))
        half.append((hi - lo)[:2] / 2)
        high.append(hi[2])
        lamps += [(k, x - (lo[0] + hi[0]) / 2, y - (lo[1] + hi[1]) / 2, r, *c) for x, y, r, c in m.get("lamps", [])]
        print("  %-22s row %d  %3.0f x %3.0f cm, %3.0f high, %5d triangles" % (m["name"], m["ring"], *(hi - lo), len(i) // 3))
    file = Path(__file__).resolve().parent / "places" / ("close_" + name + ("_night" if night else "") + ".npz")
    np.savez_compressed(file, v=np.concatenate(V).view(np.uint8).reshape(-1, VERTEX.itemsize), i=np.concatenate(I).astype(np.uint32), first=np.array(first), order=np.array(order), half=np.array(half, np.float32), high=np.array(high, np.float32),
                        ring=np.array([m["ring"] for m in made]), taken=taken, views=np.array(views, float).reshape(-1, 3), unit=np.float64(unit), lamps=np.array(lamps, np.float32).reshape(-1, 7))
    print("%-14s %d pieces, %d triangles, %.1f MB" % (file.stem, len(made), order[-1] // 3, file.stat().st_size / 1e6))