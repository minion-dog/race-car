"""The closed road out of the survey: one smooth middle line, the dashes on it, and the solid lines beside it.  Written from zero, 25 Dec 2026.

The survey knows where the car was in every picture. So everything it saw can be put on one map: the dashes, and thousands of points of the solid lines. Here a closed line is laid
into that map like a rubber band: the dashes pull it onto themselves, the solid lines hold it half a lane away from them (in a tight bend, where no dash is ever in the picture, only they do).
Ink that is neither on the middle line nor half a lane beside it (numbers, arrows, dirt) pulls at nothing."""
import math

import numpy as np

from lane import AHEAD, HALF, WIDE_N, WIDE_STEP, WIDEST, floor

STEP = 1.5                                                                          # cm from point to point of the line
NEAR = 17.0                                                                         # points of the solid lines count up to so far from the lens (cm): there they are exact
FAR, OPEN = 27.0, 4.0                                                               # ... and on a road with more room on a side (survey.open): there the line is seen only from 19 cm on; it lies at most so much further away than lane.py found it (cm)
STIFF = 100.0                                                                       # how much the line resists a sudden change of its bend
WIDTH, WIDTH_STEP = 0.07, 5.0                                                       # how much the width of the road resists being another one than usual, and changing from point to point
SMOOTH = 2.2                                                                        # the line is smoothed over so many cm in the end
ON = 1.1                                                                            # a dash belongs to the middle line if it is not further away from it (cm)
BELIEVED = 2.0                                                                      # so much counts what the car believed when it was close by (a dash: 1, a solid line on both sides: 2)
SEEN = 4                                                                            # and if it was seen in so many pictures
LINE_SEEN = 5                                                                       # a solid line is known at a place if so many points of it were seen there


def smooth(z, cm, step):
    """A closed line, smoothed; its first and second change along the way"""
    f = 2j * math.pi * np.fft.fftfreq(len(z), step)
    g = np.fft.fft(z) * np.exp(0.5 * (f * cm).real ** 2 - 0.5 * (f * cm).imag ** 2)
    return np.fft.ifft(g), np.fft.ifft(g * f), np.fft.ifft(g * f * f)


def even(z, n=None):
    """A closed line as points with equal steps: points, step, length"""
    e = np.r_[z, z[:1]]
    s = np.r_[0.0, np.cumsum(np.abs(np.diff(e)))]
    n = n or int(round(s[-1] / STEP))
    g = np.arange(n) * s[-1] / n
    return np.interp(g, s, e.real) + 1j * np.interp(g, s, e.imag), s[-1] / n, float(s[-1])


def driven(P, k0, k1):
    """The way the car drove in this lap, as a closed line"""
    z, h = P[k0:k1 + 1, 0] + 1j * P[k0:k1 + 1, 1], np.exp(1j * P[k0:k1 + 1, 2])
    keep, last = [0], z[0]
    for i in range(1, len(z)):                                                      # standing and rolling back add nothing
        if ((z[i] - last) * np.conj(h[i])).real > 0.3:
            keep.append(i)
            last = z[i]
    z = z[keep]
    s = np.r_[0.0, np.cumsum(np.abs(np.diff(z)))]
    z = z - (z[-1] - z[0]) * s / s[-1]                                              # the two ends are the same place (but for a cm or two to the side)
    z, step, _ = even(z[:-1])
    return even(smooth(z, 2.5, step)[0])


SIDE, CELL, HALVES = np.arange(-10.0, 10.01, 0.5), 0.5, (5.2, 5.8, 6.4, 7.0, 7.6)     # the middle is looked for up to so far beside the way of the car (cm); cells of the map; half roads that are tried


def believed(z, step, car, B, KB, least=3):
    """What the car believed the middle to be when it was close by: how far beside every point of the closed line z it was (cm, half of the pictures say more), and in how many pictures"""
    n = len(z)
    off, many = np.zeros(n), np.zeros(n)
    if not len(B):
        return off, many
    t = np.roll(z, -1) - np.roll(z, 1)
    t = t / np.abs(t)
    near = np.abs(car[:, None] - z).argmin(1)
    c = (near[KB][:, None] + np.arange(-int(4 / step), int(24 / step) + 1)) % n
    j = c[np.arange(len(B)), np.abs(B[:, None] - z[c]).argmin(1)]
    e = (B - z[j]) * np.conj(t[j])
    ok = np.abs(e.real) < 1.5 * step
    j, e, k = j[ok], e.imag[ok], KB[ok]
    for i in np.unique(j):
        q = np.abs((j - i + n // 2) % n - n // 2) * step < 1.6
        if q.sum() >= least:
            off[i], many[i] = np.median(e[q]), len(np.unique(k[q]))
    return off, many


def middle(z, step, dash, seen, E, gap, off, many):
    """Where beside the way of the car (closed line z) is the middle of the road? Dashes lie on it, a solid line half a lane to its left and to its right, and none on it. And the car believed
    it to be off cm beside z, in so many pictures: in a corner the outer solid line may run far away from the dashes, that was sorted out while driving.
    Of all lines through this strip the one that is right most of the way round (dynamic programming); how wide the road is comes out as well"""
    n, m = len(z), len(SIDE)
    t = np.roll(z, -1) - np.roll(z, 1)
    t = t / np.abs(t)
    x0, y0 = z.real.min() - 26, z.imag.min() - 26
    w, h = int((np.ptp(z.real) + 52) / CELL) + 1, int((np.ptp(z.imag) + 52) / CELL) + 1

    def cells(p):
        return np.clip(((p.imag - y0) / CELL + 0.5).astype(int), 0, h - 1), np.clip(((p.real - x0) / CELL + 0.5).astype(int), 0, w - 1)

    L = np.zeros((h, w))
    np.add.at(L, cells(E), 1.0)
    L = 1 - np.exp(-L / 2.0)
    k = np.array([0.6, 1.0, 0.6])                                                   # a bit wider: the car knows its places to half a cm
    wide = np.maximum.reduce([np.roll(L, (a, b), (0, 1)) * k[a + 1] * k[b + 1] for a in (-1, 0, 1) for b in (-1, 0, 1)])
    P = z[:, None] + 1j * t[:, None] * SIDE                                         # [place][how far beside]
    j = np.abs(dash[:, None] - z).argmin(1)
    D = np.zeros((n, m))
    for a in range(-4, 5):                                                          # the row of dashes: also between them
        i = (j + a) % n
        e = (dash - z[i]) * np.conj(1j * t[i])
        ok = np.abs(e.imag) < 0.75 * gap
        for q in np.nonzero(ok)[0]:
            D[i[q]] = np.maximum(D[i[q]], np.exp(-0.5 * ((SIDE - e[q].real) / 0.7) ** 2) * min(seen[q] / 8.0, 1.0))
    yield
    on, G = wide[cells(P)], []
    for half in HALVES:
        a, b = wide[cells(P + 1j * t[:, None] * half)], wide[cells(P - 1j * t[:, None] * half)]
        inside = np.maximum(wide[cells(P + 1j * t[:, None] * half * 0.5)], wide[cells(P - 1j * t[:, None] * half * 0.5)])
        G.append(D * (1 - on) + 0.8 * a + 0.8 * b + 0.4 * a * b - 1.2 * on - 0.8 * inside - 0.02 * np.abs(SIDE))
    yield
    B = np.exp(-0.5 * ((SIDE - off[:, None]) / 0.8) ** 2) * np.minimum(many / 5.0, 1.0)[:, None]
    G = [q + BELIEVED * B for q in G]
    G, h = np.stack(G, 1), len(HALVES)                                              # [place][how wide][how far beside]
    F, W, C = np.zeros((h, m)), np.zeros((2 * n, h, m), np.int8), np.full((5, h, m), -9e9)
    for i in range(2 * n):                                                          # twice round: then the beginning does not matter
        for k, q in enumerate((-2, -1, 0, 1, 2)):
            C[k, :, max(-q, 0):m - max(q, 0)] = F[:, max(q, 0):m + min(q, 0)] - 0.12 * q * q
        W[i] = C.argmax(0)
        F = C.max(0) + G[i % n]
        if i % 120 == 119:
            yield
    k, q = np.unravel_index(int(F.argmax()), F.shape)
    best, way = (float(F.max()), HALVES[k]), np.zeros(2 * n, int)
    for i in range(2 * n - 1, -1, -1):
        way[i] = q
        q = min(max(q + int(W[i, k, q]) - 2, 0), m - 1)
    s = np.roll(way[n // 2:n // 2 + n], n // 2)
    z = z + 1j * t * SIDE[s]
    z, step, _ = even(z)
    return even(smooth(z, 2.5, step)[0]), best[1], best[0] / (2 * n)


def lay(V, same):
    """V = the survey after fit(), same = what round() gave.  A bit of work with every step; ends with V.road = dict, or None if it is no road"""
    P, V.road = V.P, None
    k0, k1 = int(V.near[same[-1][1], 1]), int(V.near[same[-1][0], 1])
    dash, seen = V.M[:, 0] + 1j * V.M[:, 1], np.bincount(V.who, V.N, len(V.who))[V.ids]
    dash, seen = dash[seen >= SEEN], seen[seen >= SEEN].astype(float)
    E, K = [], []                                                                   # the solid lines on the map; in which picture
    for k, l in enumerate(V.lines):
        l = np.asarray(l, float).reshape(-1, 2)
        if len(l):
            x, y = floor(l[:, 0], l[:, 1])
            ok = np.isfinite(x) & (np.hypot(x, y) < (FAR if any(V.open) else NEAR))
            if ok.any():
                X, Y = V.world(P[k], x[ok] + AHEAD, y[ok])
                E.append(X + 1j * Y)
                K.append(np.full(len(X), k))
    E, K = np.concatenate(E), np.concatenate(K)
    car = P[:, 0] + 1j * P[:, 1]
    KB = np.repeat(np.arange(len(P)), [len(q) for q in V.middle])
    B = np.concatenate([np.asarray(q, complex) for q in V.middle])
    B = car[KB] + np.exp(1j * P[KB, 2]) * B
    yield
    z, step, S = driven(P, k0, k1)
    (z, step, S), half, V.like = yield from middle(z, step, dash, seen, E, V.gap, *believed(z, step, car, B, KB))
    yield
    z, step, S = even(z, int(round(S / (2 * STEP))))
    wide, more = [q or half for q in V.open], np.zeros((2, len(z)))                 # half the road, and how much more it is place by place (left, right)
    t = np.roll(z, -1) - np.roll(z, 1)
    t = t / np.abs(t)
    c = (np.abs(car[:, None] - z).argmin(1)[K][:, None] + np.arange(-2, int(24 / step))) % len(z)
    j = c[np.arange(len(E)), np.abs(E[:, None] - z[c]).argmin(1)]
    d = (E - z[j]) * np.conj(t[j])
    for k, sign in ((0, 1), (1, -1)):                                               # where a solid line runs far out all the time, that is so from the beginning: it must not pull the middle after it
        q = np.full(len(z), wide[k])
        e = d.imag * sign
        ok = (np.abs(d.real) < 1.2 * step) & (e > 3.0) & (e < (V.open[k] + OPEN if V.open[k] else WIDEST))
        some = np.zeros(len(z), bool)
        for i in np.unique(j[ok]):
            u = np.sort(e[ok & (j == i)])
            if len(u) >= 6:
                q[i], some[i] = u[len(u) // 4], True                                 # the first line, not one behind it
        if V.open[k] and some.any():                                                 # it may be wide only on a piece: where nothing was seen it is as wide as before and after that place
            i = np.nonzero(some)[0]
            q = np.interp(np.arange(len(z)), np.r_[i[-1] - len(z), i, i[0] + len(z)], q[np.r_[i[-1], i, i[0]]])
        more[k] = np.convolve(np.r_[q[-1], q, q[0]], [0.25, 0.5, 0.25], "valid") - wide[k]
    yield
    for turn, (gd, ge) in enumerate(((2.0, 2.0), (1.8, 1.8), (1.5, 1.5), (1.2, 1.2), (1.0, 1.0), (0.8, 0.8), (0.7, 0.7), (0.7, 0.7))):
        n = len(z)
        t = np.roll(z, -1) - np.roll(z, 1)
        t = t / np.abs(t)
        bend = np.angle(np.roll(t, -1) * np.conj(t)) / step
        near = np.abs(car[:, None] - z).argmin(1)                                   # the car's place in every picture
        w, r = np.zeros((3, n)), np.zeros((3, n))                                   # pull at every point of the line, by the dashes, by the left and the right line: how strong, where to
        j = np.abs(dash[:, None] - z).argmin(1)
        d = ((dash - z[j]) * np.conj(1j * t[j])).real
        g = np.minimum(seen, 15.0) / 5.0 * np.exp(-0.5 * (d / gd) ** 2)
        for q in (-1, 0, 1) if step < 2 else (0,):                                  # a dash is about 3 cm long
            np.add.at(w[0], (j + q) % n, g)
            np.add.at(r[0], (j + q) % n, g * d)
        off, many = believed(z, step, car, B, KB)                                    # and what the car believed when it was there
        g = 0.12 * np.minimum(many, 10.0) * np.exp(-0.5 * (off / (2 * gd)) ** 2) * (step / STEP)
        w[0], r[0] = w[0] + g, r[0] + g * off
        c = (near[K][:, None] + np.arange(-3, int(26 / step))) % n                   # the lines beside the piece of road in front of the car only
        j = c[np.arange(len(E)), np.abs(E[:, None] - z[c]).argmin(1)]
        d = ((E - z[j]) * np.conj(1j * t[j])).real
        a = np.abs(((E - z[j]) * np.conj(t[j])).real) < 1.2 * step
        for k, sign in ((0, 1), (1, -1)):
            e = d - sign * (wide[k] + more[k][j])
            ok = a & (np.abs(e) < 3 * ge) & (d * sign > 2.0)
            g = 0.12 * np.exp(-0.5 * (e[ok] / ge) ** 2)
            np.add.at(w[1 + k], j[ok], g)
            np.add.at(r[1 + k], j[ok], g * (d[ok] - sign * wide[k]))
        f = np.minimum(1.0, 5.0 / np.maximum(w, 1e-9))                              # many points say the same: more than so much pull is not worth more
        w, r = w * f, r * f
        I, A, y = np.arange(n), np.zeros((3 * n, 3 * n)), np.zeros(3 * n)           # unknown: how far the line moves to the left, how much wider the road is on the left and on the right
        A[I, I] = w.sum(0) + 1e-4
        y[:n] = r.sum(0)
        for k, sign in ((1, 1), (2, -1)):
            A[k * n + I, k * n + I] = w[k] + WIDTH + 2 * WIDTH_STEP
            A[k * n + I, k * n + (I + 1) % n] = A[k * n + (I + 1) % n, k * n + I] = -WIDTH_STEP
            A[I, k * n + I] = A[k * n + I, I] = sign * w[k]
            y[k * n:(k + 1) * n] = sign * r[k]
        G = np.zeros((n, n))                                                        # the change of the bend from point to point
        for q, v in ((-1, -1.0), (0, 3.0), (1, -3.0), (2, 1.0)):
            G[I, (I + q) % n] = v
        c = STIFF * (STEP / step) ** 5
        A[:n, :n] += c * G.T @ G
        y[:n] -= c * G.T @ ((np.roll(bend, -1) - bend) * step ** 2)
        x = np.linalg.solve(A, y)
        more = x[n:].reshape(2, n)
        z = z + 1j * t * x[:n]
        s = np.r_[0.0, np.cumsum(np.abs(np.diff(np.r_[z, z[:1]])))]
        z, step, S = even(z, int(round(s[-1] / (2 * STEP if turn < 4 else STEP))))   # first with few points, that is quicker
        g = np.arange(len(z)) * step
        more = np.stack([np.interp(g, s, np.r_[q, q[:1]]) for q in more])
        yield
        for k in (0, 1):                                                            # how wide is the road usually?
            q = float(np.median(more[k]))
            wide[k], more[k] = wide[k] + q, more[k] - q
        yield
    z = smooth(z, SMOOTH, step)[0]
    s = np.r_[0.0, np.cumsum(np.abs(np.diff(np.r_[z, z[:1]])))]
    z, step, S = even(z)
    n = len(z)
    more = np.stack([np.interp(np.arange(n) * step, s, np.r_[q, q[:1]]) for q in more])
    # the dashes on it
    t = np.roll(z, -1) - np.roll(z, 1)
    t = t / np.abs(t)
    j = np.abs(dash[:, None] - z).argmin(1)
    e = (dash - z[j]) * np.conj(t[j])
    ok = np.abs(e.imag) < ON
    s, q, c = ((j * step + e.real) % S)[ok], dash[ok], seen[ok]
    i = np.argsort(s)
    s, q, c = s[i], q[i], c[i]
    gap = float(np.median(np.diff(s)))
    gap = float(np.median(np.diff(s)[np.abs(np.diff(s) - gap) < 0.35 * gap]))
    while len(s) > 8:                                                               # the same dash twice, or a bit of dirt between two
        g = np.diff(np.r_[s, s[0] + S])
        i = int(g.argmin())
        if g[i] > 0.55 * gap:
            break
        k = (i + 1) % len(s)
        if g[i] < 0.3 * gap:                                                         # the same one: in the middle, by how often each was seen
            m = c[k] / (c[i] + c[k])
            q[i], s[i], c[i] = q[i] + (q[k] - q[i]) * m, (s[i] + g[i] * m) % S, c[i] + c[k]
        else:                                                                       # the one that fits worse between its neighbours goes
            def off_by(x):
                a, b = s[(x - 1) % len(s)], s[(x + 1) % len(s)]
                return abs(((s[x] - a) % S) / gap - round(((s[x] - a) % S) / gap)) + abs(((b - s[x]) % S) / gap - round(((b - s[x]) % S) / gap)) - 0.01 * min(c[x], 30)
            k = max((i, k), key=off_by)
        q, s, c = np.delete(q, k), np.delete(s, k), np.delete(c, k)
        i = np.argsort(s)
        q, s, c = q[i], s[i], c[i]
    yield
    def at(x):
        x = (np.asarray(x) % S) / step
        i = np.floor(x).astype(int)
        f = x - i
        return z[i % n] * (1 - f) + z[(i + 1) % n] * f
    Q, G, W = [], [], []                                                            # holes are filled: places in the usual distance, but nobody saw a dash there
    for i in range(len(s)):
        Q.append(q[i]); G.append(False); W.append(s[i])
        d = (s[(i + 1) % len(s)] - s[i]) % S
        for k in range(1, max(int(round(d / gap)), 1)):
            W.append(s[i] + d * k / max(int(round(d / gap)), 1)); Q.append(complex(at(W[-1]))); G.append(True)
    # the solid lines place by place
    near = np.abs(car[:, None] - z).argmin(1)
    c = (near[K][:, None] + np.arange(-3, int(26 / step))) % n
    j = c[np.arange(len(E)), np.abs(E[:, None] - z[c]).argmin(1)]
    e = (E - z[j]) * np.conj(t[j])
    cell = (((j * step + e.real - W[-1]) % S) / WIDE_STEP).astype(int) % WIDE_N
    table = np.zeros((2, WIDE_N, 2))
    points = np.zeros((2, WIDE_N))                                                  # of how many points that is, for unseen()
    for side, sign in ((0, 1), (1, -1)):
        d = sign * e.imag
        ok = (np.abs(d - wide[side] - more[side][j]) < 1.5) & (np.abs(e.real) < 1.5 * step)
        for b in np.unique(cell[ok]):
            u = d[ok][cell[ok] == b]
            m = float(np.median(u))
            table[side, b] = m, min(40.0, float((np.abs(u - m) < 0.5).sum()))
        points[side] = table[side, :, 1]
        if V.open[side]:                                                             # no place without a width: usual is not the same everywhere here
            b = np.unique(((np.arange(n) * step - W[-1]) % S / WIDE_STEP).astype(int) % WIDE_N, return_index=True)
            b, i = (q[table[side, b[0], 1] < 12.0] for q in b)
            table[side, b] = np.stack([wide[side] + more[side][i], np.full(len(b), 12.0)], 1)
    zero = W[-1]                                                                    # cm 0 is the last dash
    fine = at(zero + np.arange(n) * step)
    _, v, a = smooth(fine, 1.0, step)
    V.road = dict(q=np.array(Q), size=np.r_[(np.array(W[:-1]) - zero) % S, S], S=S, ghost=np.array(G), gap=gap, half=wide, wide=table, points=points, open=V.open, z=fine, th=np.unwrap(np.angle(v)), k=(np.conj(v) * a).imag / np.abs(v) ** 3)
    yield


def unseen(road):
    """The longest piece of the closed road of which the camera has seen nothing, no dash on it and no solid line beside it: how long it is (cm) and where it ends (cm along the road).
    There the car was off the road, and the survey only knows how it came from one end to the other: that is no road"""
    S, dashes = road["S"], np.sort(np.r_[road["size"][:-1], 0.0][~road["ghost"]])
    longest = 0.0, 0.0
    for a, b in zip(dashes, np.r_[dashes[1:], dashes[:1] + S]):
        run = 0.0
        for s in np.arange(a + 0.5, b, 1.0):
            run = 0.0 if road["points"][:, int((s % S) / WIDE_STEP)].max() >= LINE_SEEN else run + 1.0
            longest = max(longest, (run, s % S))
    return longest
