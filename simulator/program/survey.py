"""The road, worked out from all pictures of the first lap together.  Written from zero, 25 Dec 2026.

lane.py learns the road picture by picture: good enough to drive on slowly, but every small error of the way stays in it, and in a tight bend no dash is in the picture at all.
Here everything the car saw and did in its first lap is kept: how far it drove and turned from picture to picture, and where every dash and every solid line was seen. When the car comes
round to the start again, all places of the car, all dashes and all pieces of the solid lines are moved until everything fits together best (least squares). So an error in a bend is found by
what the car saw before and after it. In a tight bend no dash is in the picture; there the solid lines alone hold the road together: the line seen before the bend is the same as after it.

    s = Survey()
    s.add(t, way, turn, dashes, lines, known, err)     every picture
    same = s.round()                              now and then: has the car come round? [(dash now, dash one lap ago)] or None
    for _ in s.fit(same): ...                     a bit of work with every step; then s.P = the places of the car, s.M = the dashes"""
import copy
import math

import cv2
import numpy as np

from lane import AHEAD, LENS, floor, picture, wrap

SEE = 24.0                                                                          # dashes up to so far away count (cm)
FORGET = 14.0                                                                       # a dash that was not seen for so many cm of way is not looked for any more, until the lap closes
WAY_ERR, TURN_ERR = (0.15, 0.08), (0.006, 0.05)                                     # how exactly the way (cm) and the turning (rad) from picture to picture are known: always, and share of it
SCALE_ERR = 0.03, 0.08                                                              # and how much both may be wrong all the time in the same way
NOD, TILT, ROLL = 0.004, 0.008, 0.008                                               # the camera nods from picture to picture, and may sit a little differently than was found out before: tilted up, turned sideways (rad)
YAW, ASKEW = 0.012, 0.04                                                             # the same for how far beside the way of the car it looks: known from before; nothing measured yet (rad)
UPWARDS, SIDEWAYS = 0.02, 0.015                                                     # and so much differently than believed when nothing was measured yet in this drive (rad)
PIXEL, INK = 1.5, 0.25                                                              # how exactly the middle of a dash is seen: pixels, and cm on the board
LINE, LINE_SEE, ACROSS = 2.5, 17.0, 1.8                                              # a solid line is kept as straight pieces of this length; points on it count up to so far away; and belong to a piece if they are not further beside it (cm)
LINE_FAR = 27.0                                                                     # ... and up to so far away on a road with more room on a side (lane.open): there the line comes into the picture only 19 to 24 cm away
LINE_KEEP, LINE_W = 25.0, 0.3                                                       # a piece that was not seen for so many cm of way is not looked for any more, until the lap closes; the points of one picture err together: each counts only so much


AGAIN, BEFORE, GRID = 65.0, 100.0, 0.4                                               # has it come round? What was seen first in the last so many cm is laid on what was seen last so many cm ago; cm per cell of the quick look
EDGE = 0.35                                                                         # a piece of an edge counts so much, a dash 1: there are many of them, and on a straight they do not say where along the road it is
ENOUGH, SHARE, CLEAR = 8.0, 0.62, 2.6                                               # so much must fit, so much of everything seen lately, and so much more than at any other place
PIECE, BACKWARDS = 4.0, 90.0                                                          # by_walk(): goes back over the last so many cm of way in pieces of so many cm
DRIFT = (0.10, 0.06), (0.010, 0.25)                                                 # how far the two laps may drift apart from piece to piece: cm, share of the way; rad, share of the turning (in a tight bend no dash is in the picture, and the car misjudges its turning by up to 15 %)
SAME, MISSED = (0.7, 0.5), (-2.0, -0.35)                                            # how exactly a dash and an edge lie where they lay a lap ago (cm); what one of them counts that is not there
SURE, SURE_CM, SURER, LONG = 14.0, 0.6, 1.5, 30.0                                     # so much must speak for the best place (natural logarithm of the odds), and so much more for every cm of way; so much more than for any other one; over so many cm at least
AGREED = 1.0                                                                            # the two older ways only count if by_walk() finds their place so much better than any other one
NOT_YET = 0.0, 0.0, 9.0, 1.0                                                        # tilt() saw no road: the camera sits as believed, as unsure as can be

def fits(d, much):
    return np.exp(-0.5 * (d / much) ** 2)


def far(P, box, size, ends=None):
    """A map of the old things: how far is it from every cell to the nearest one (cm)"""
    m = np.full((size, size), 255, np.uint8)
    q = lambda z: np.stack([(z.real - box[0]) / GRID, (z.imag - box[1]) / GRID], 1).round().astype(np.int32)
    if ends is None:
        p = q(P)
        p = p[((p >= 0) & (p < size)).all(1)]
        m[p[:, 1], p[:, 0]] = 0
    else:
        cv2.polylines(m, np.stack([q(P), q(ends)], 1).reshape(-1, 2, 1, 2), False, 0)
    return np.minimum(cv2.distanceTransform(m, cv2.DIST_L2, 3) * GRID, 9.0)


def spread(r):
    """How exactly a dash is seen at this distance (cm)"""
    return 0.30 + 0.010 * r + 0.0011 * r * r


GROWS = "t way turn how pose obs lines err middle solid pair ink gaps raw".split()             # what gets longer with every picture
MOVES = "L W N last near Z D2 ZW zlast zway".split()                                          # what moves or grows a bit


class Survey:
    free, hope = (SCALE_ERR, TILT, ROLL), (0.0, 0.0)                                # hope: so far from LENS the tilt and the turn to the side are believed to be before anything is measured
    wish, yaw = (0.0, YAW), 0.0                                                     # so far from LENS it is believed to look beside the way of the car, and how sure that is; what fit() found (rad)
    open = None, None                                                               # as lane.open: how far the line lies on a side with more room than usual
    report = None                                                                   # how well the last look for the start of the lap fitted, for the log

    def __init__(self, gap=5.5):
        self.t, self.way, self.turn, self.how, self.pose, self.obs, self.lines = [], [], [], [], [], [], []
        self.L, self.W, self.N = np.zeros((0, 2)), np.zeros(0), np.zeros(0, int)    # dashes: place, weight, how often seen
        self.last, self.near = np.zeros(0), np.zeros((0, 2))                        # way when it was seen last; from how near it was seen (cm) and in which picture
        self.pair = []                                                              # (picture, number in the picture, dash)
        self.gone, self.gap, self.bent, self.gaps = 0.0, gap, 0.0, []
        self.Z, self.D2 = np.zeros(0, complex), np.zeros(0, complex)                # pieces of the solid lines: middle; direction (squared: a line has no front end), adds up over all points
        self.ZW, self.zlast, self.zway = np.zeros(0), np.zeros(0), np.zeros(0)      # weight, way when it was seen last and first
        self.raw = []                                                               # every dash in the picture (column, row), also those that seemed too far away: with another tilt they are not
        self.err, self.middle = [], []                                                      # the middle of the road in front of the car, as it was believed in every picture
        self.solid, self.ink = [], []                                               # points on solid lines in every picture (column, row, ahead, left, direction); (picture, number, piece)

    def points(self, lines):
        """The points on solid lines near the car, with the direction of the line there (from the points beside it in the same picture)"""
        q = np.asarray(lines, float).reshape(-1, 2)
        if len(q) < 2:
            return np.zeros((0, 5), complex)
        x, y = floor(q[:, 0], q[:, 1])
        ok = np.isfinite(x) & (np.hypot(x, y) < (LINE_FAR if any(self.open) else LINE_SEE))
        q, z = q[ok], x[ok] + 1j * y[ok]
        d = z[:, None] - z
        d = np.where(np.abs(d) < 3.0, d, 0)
        a, b = (d * d).sum(1), (np.abs(d) ** 2).sum(1)
        ok = (np.abs(a) > 0.85 * b) & (b > 0.3)
        return np.stack([q[ok, 0], q[ok, 1], z[ok].real, z[ok].imag, np.sqrt(a[ok] / np.abs(a[ok]))], 1)

    def add(self, t, way, turn, dashes, lines=(), known=True, err=0.0, middle=()):
        """One picture. way (cm), turn (rad): the movement since the last one, err: how unsure the way is (cm); dashes [(column, row, scale, length, ink)], lines [(column, row)];
        middle: where lane.py believed the middle of the road just in front of the car (cm ahead of the rear axle + 1j cm left)"""
        D = np.asarray([q[:2] for q in dashes if len(q) < 5 or q[4] < 1.0], float).reshape(-1, 2)       # 1 and more: cut off by the edge of the picture, its middle is somewhere else
        self.raw.append(D)
        x, y = floor(D[:, 0], D[:, 1]) if len(D) else (np.zeros(0), np.zeros(0))
        r = np.hypot(x, y)
        ok = np.isfinite(r) & (r < SEE)
        D, x, y, r = D[ok], x[ok] + AHEAD, y[ok], r[ok]
        if len(x) > 2 and len(self.gaps) < 600:                                     # how far is it from dash to dash here?
            d = np.hypot(x[:, None] - x, y[:, None] - y) + 99.0 * np.eye(len(x))
            self.gaps += d.min(1)[r < 17].tolist()
            if len(self.gaps) > 20:
                self.gap = min(max(float(np.median(self.gaps)), 3.0), 9.0)
        s, k = spread(r), len(self.pose)
        p = self.pose[-1].copy() if k else np.zeros(3)
        a = p[2] + 0.5 * turn
        p += (way * math.cos(a), way * math.sin(a), turn)
        self.gone, self.bent = self.gone + abs(way), self.bent + turn
        how = math.hypot(WAY_ERR[0] + WAY_ERR[1] * abs(way), err), 0.08 + 0.05 * abs(way), (TURN_ERR[0] if known else 0.03) + TURN_ERR[1] * abs(turn)
        near = np.nonzero(self.gone - self.last < FORGET)[0]
        Q = self.points(lines)
        z, e, zs = Q[:, 2].real + AHEAD + 1j * Q[:, 3].real, Q[:, 4], self.doubt(Q)
        lnear = np.nonzero(self.gone - self.zlast < LINE_KEEP)[0]
        guess, pair = p.copy(), []
        for _ in range(3):
            H, b = self.moved(guess - p, a, how)
            pair, used = [], 0
            if len(near) and len(x):
                X, Y = self.world(p, x, y)
                d = np.hypot(X[:, None] - self.L[near, 0], Y[:, None] - self.L[near, 1])
                i, j = d.argmin(1), d.argmin(0)
                u = np.arange(len(x))
                u = u[(j[i] == u) & (d[u, i] < 0.42 * self.gap + 0.02 * r)]
                w = near[i[u]]
                pair, used = list(zip(u.tolist(), w.tolist())), len(u)
                self.pull(H, b, X[u] - p[0], Y[u] - p[1], self.L[w, 0] - X[u], self.L[w, 1] - Y[u], s[u])
            if len(lnear) and len(z):
                u, w = self.on(p, z, e, lnear)
                used += len(u)
                self.press(H, b, np.exp(1j * p[2]) * z[u], p, w, zs[u])
            if not used:
                break
            p = p + np.linalg.solve(H, b)
        self.keep(p, Q, z, e, zs, lnear, k)
        X, Y = self.world(p, x, y)
        seen = dict(pair)
        for u in range(len(x)):
            g = 1 / s[u] ** 2
            if u in seen:
                w = seen[u]
                self.W[w] += g
                self.L[w] += (np.array([X[u], Y[u]]) - self.L[w]) * g / self.W[w]
                self.N[w], self.last[w] = self.N[w] + 1, self.gone
                if r[u] < self.near[w, 0]:
                    self.near[w] = r[u], k
            elif not len(near) or np.hypot(X[u] - self.L[near, 0], Y[u] - self.L[near, 1]).min() > 0.6 * self.gap:
                w = len(self.L)
                self.L, self.W, self.N = np.r_[self.L, [[X[u], Y[u]]]], np.r_[self.W, g], np.r_[self.N, 1]
                self.last, self.near, near = np.r_[self.last, self.gone], np.r_[self.near, [[r[u], k]]], np.r_[near, w]
            else:
                continue
            self.pair.append((k, u, w))
        self.pose.append(p)
        self.t.append(t)
        self.way.append(way)
        self.turn.append(turn)
        self.how.append(how)
        self.obs.append(np.stack([D[:, 0], D[:, 1], x - AHEAD, y], 1))
        self.lines.append(lines)
        self.err.append(err)
        self.middle.append(middle)

    @staticmethod
    def world(p, x, y):
        """cm ahead of the rear axle, cm left -> map"""
        c, s = math.cos(p[2]), math.sin(p[2])
        return p[0] + c * x - s * y, p[1] + s * x + c * y

    # ---- one step towards the place of the car that fits the way it drove, the dashes and the solid lines it knows: H x = b
    @staticmethod
    def moved(back, a, how):
        c, q = math.cos(a), math.sin(a)
        T = np.array([[c, q, 0.0], [-q, c, 0.0], [0.0, 0.0, 1.0]]) / np.array(how)[:, None]
        H = T.T @ T
        return H, H @ back

    @staticmethod
    def pull(H, b, dx, dy, ex, ey, s):
        """... and the dashes: dx dy from the car to the dash, ex ey from there to where it should be"""
        g = 1 / (s * s + 0.01) / (1 + (ex * ex + ey * ey) / (4 * s * s))
        J = np.zeros((2, len(s), 3))
        J[0, :, 0], J[0, :, 2], J[1, :, 1], J[1, :, 2] = 1, -dy, 1, dx
        H += (J[0] * g[:, None]).T @ J[0] + (J[1] * g[:, None]).T @ J[1]
        b += J[0].T @ (g * ex) + J[1].T @ (g * ey)

    def press(self, H, b, d, p, w, s):
        """... and the solid lines: d from the car to the point, which must lie on piece w, no matter where along it"""
        n = 1j * self.along(w)
        e = ((self.Z[w] - p[0] - 1j * p[1] - d) * np.conj(n)).real
        g = LINE_W / (s * s + 0.02) / (1 + e * e / (4 * s * s))
        J = np.stack([n.real, n.imag, (1j * d * np.conj(n)).real], 1)
        H += (J * g[:, None]).T @ J
        b += J.T @ (g * e)

    # ---- the pieces of the solid lines
    def along(self, w):
        return np.sqrt(self.D2[w] / np.abs(self.D2[w]))

    def doubt(self, Q):
        """How exactly a point on a line is known across the line (cm)"""
        if not len(Q):
            return np.zeros(0)
        x, y, n = Q[:, 2].real, Q[:, 3].real, 1j * Q[:, 4]
        T = np.linalg.inv(self.pixels(x, y))
        return np.sqrt((PIXEL * np.hypot(T[:, 0, 0] * n.real + T[:, 1, 0] * n.imag, T[:, 0, 1] * n.real + T[:, 1, 1] * n.imag)) ** 2 + (NOD * (x * x + y * y) / LENS[6] * n.real) ** 2 + INK ** 2)

    def on(self, p, z, e, near):
        """Which point (cm ahead of the rear axle + 1j left, direction e) lies on which piece? numbers of the points, numbers of the pieces"""
        f = np.exp(1j * p[2])
        t = self.along(near)
        d = (p[0] + 1j * p[1] + f * z)[:, None] - self.Z[near]
        a, c = np.abs((d * np.conj(t)).real), np.abs((d * np.conj(t)).imag)
        ok = (a < 0.75 * LINE) & (c < ACROSS) & (np.abs(((f * e)[:, None] * np.conj(t)).real) > 0.87)
        d = np.where(ok, a + 2 * c, 99.0)
        i = d.argmin(1)
        u = np.nonzero(d[np.arange(len(z)), i] < 99)[0]
        return u, near[i[u]]

    def keep(self, p, Q, z, e, s, near, k):
        """The points of this picture go into the pieces they lie on, or begin new ones"""
        self.solid.append(Q)
        if not len(z):
            return
        f = np.exp(1j * p[2])
        P, e2, g = p[0] + 1j * p[1] + f * z, (f * e) ** 2, 1 / s ** 2
        u, w = self.on(p, z, e, near) if len(near) else (np.zeros(0, int), np.zeros(0, int))
        for i, j, m in zip(u.tolist(), w.tolist(), (1j * self.along(w)).tolist()):
            self.ZW[j] += g[i]
            self.Z[j] += m * ((P[i] - self.Z[j]) * m.conjugate()).real * g[i] / self.ZW[j]
            self.D2[j] += e2[i] * g[i]
            self.ink.append((k, i, j))
        self.zlast[w] = self.gone
        for i in np.setdiff1d(np.arange(len(z)), u).tolist():
            same = np.abs((e2[i] * np.conj(self.D2[near])).real) > 0.5 * np.abs(self.D2[near])
            if (np.abs(P[i] - self.Z[near])[same] < 0.75 * LINE).any():
                continue
            near = np.r_[near, len(self.Z)]
            self.Z, self.D2, self.ZW = np.r_[self.Z, P[i]], np.r_[self.D2, e2[i] * g[i]], np.r_[self.ZW, g[i]]
            self.zlast, self.zway = np.r_[self.zlast, self.gone], np.r_[self.zway, self.gone]
            self.ink.append((k, i, near[-1]))

    # ---- has the car come round?
    def far_enough(self):
        return abs(self.bent) >= 5.2 and self.gone >= 120

    def light(self):
        """Only what round() needs, for the other process"""
        V = Survey(self.gap)
        V.way, V.pose, V.gone, V.bent = np.array(self.way), np.array(self.pose), self.gone, self.bent
        V.L, V.N, V.last, V.near, V.Z, V.D2, V.ZW, V.zlast, V.zway = self.L, self.N, self.last, self.near, self.Z, self.D2, self.ZW, self.zlast, self.zway
        return V

    def round(self):
        """Has the car come round? Gives [(dash now, dash one lap ago)], or None"""
        if not self.far_enough():
            return None
        same = self.by_walk()
        return same or next((q for q in (way() for way in (self.by_edges, self.by_dashes)) if q and self.agreed(q)), None)

    def beside(self, P, t, old):
        """Points of new edges P with their direction t: how far across from the old edges do they lie (cm, nan = none there), and the normal there"""
        if not len(P) or not len(old):
            return np.full(len(P), np.nan), np.zeros(len(P), complex)
        o = self.along(old)
        d = (P[:, None] - self.Z[old]) * np.conj(o)
        q = np.where((np.abs(d.real) < 0.75 * LINE) & (np.abs((t[:, None] * np.conj(o)).real) > 0.87), np.abs(d.imag), 99.0)
        u, i = np.arange(len(P)), q.argmin(1)
        return np.where(q[u, i] < 2.0, d.imag[u, i], np.nan), 1j * o[i]

    def by_edges(self):
        """What was seen lately, dashes and edges, is laid on what was seen one lap ago, as it lies on the board. Gives [(dash now, dash then)], or None"""
        L, Q = self.L[:, 0] + 1j * self.L[:, 1], np.array(self.pose)
        s = np.cumsum(np.abs(self.way))
        k = self.near[:, 1].astype(int)
        good = (self.N >= 4) & (self.near[:, 0] < 14)
        new, old = np.nonzero(good & (s[k] > s[-1] - AGAIN))[0], np.nonzero(good & (s[k] < s[-1] - BEFORE))[0]
        strong = self.ZW > 25
        zn, zo = np.nonzero(strong & (self.zway > self.gone - AGAIN))[0], np.nonzero(strong & (self.zlast < self.gone - BEFORE))[0]
        if len(new) < 4 or len(old) < 8:
            return None
        A, B, E, e = L[new], L[old], self.Z[zn], self.along(zn)
        c = int(np.abs(A - A.mean()).argmin())
        J = np.nonzero(np.abs(B - A[c]) < 6 + 0.09 * s[-1])[0]
        th = Q[k[new[c]], 2] - Q[k[old[J]], 2]                                           # the car's own direction beside both dashes
        J = J[(np.abs(wrap(th)) < 0.6) & (np.abs(th - math.copysign(2 * math.pi, self.bent)) < 0.9)]
        if not len(J):
            return None
        # a quick look at all of them, turned a little to both sides: with maps of the distance to the old dashes and the old edges
        P = np.r_[A, E - 0.4 * LINE * e, E + 0.4 * LINE * e] - A[c]
        r = float(np.abs(P).max()) + 2
        box, size = (B[J].real.min() - r, B[J].imag.min() - r), max(np.ptp(B[J].real), np.ptp(B[J].imag)) + 2 * r
        size = int(size / GRID) + 2
        o = self.along(zo)
        maps = far(B, box, size), far(self.Z[zo] - 0.5 * LINE * o, box, size, self.Z[zo] + 0.5 * LINE * o)
        f = np.arange(-0.24, 0.25, 0.04)
        z = B[J][:, None, None] + np.exp(1j * f)[None, :, None] * P
        i, j = ((z.imag - box[1]) / GRID).round().astype(int), ((z.real - box[0]) / GRID).round().astype(int)
        n = len(A)
        g = fits(maps[0][i[..., :n], j[..., :n]], 0.9).sum(2) + 0.5 * EDGE * fits(maps[1][i[..., n:], j[..., n:]], 0.9).sum(2)
        out = []
        for a in np.argsort(-g.max(1))[:7].tolist():                                     # the best ones exactly: the dashes on the dashes, the edges on the edges
            turn, z1, u = np.exp(1j * f[g[a].argmax()]), B[J[a]], ()
            for step in range(6):
                z = z1 + turn * (A - A[c])
                D = np.abs(z[:, None] - B)
                i, b = D.argmin(1), D.argmin(0)
                u = np.nonzero((b[i] == np.arange(n)) & (D[np.arange(n), i] < 0.4 * self.gap))[0]
                p = z1 + turn * (E - A[c])
                q, m = self.beside(p, turn * e, zo)
                if len(u) < 3 or step == 5:
                    break
                d, y, ok = B[i[u]] - z[u], z[u] - z1, np.isfinite(q)
                w = np.sqrt(EDGE * (0.1 + fits(q[ok], 0.7)))
                X = np.concatenate([np.stack([np.ones(len(u)), np.zeros(len(u)), -y.imag], 1), np.stack([np.zeros(len(u)), np.ones(len(u)), y.real], 1),
                                    np.stack([m[ok].real, m[ok].imag, (1j * (p[ok] - z1) * np.conj(m[ok])).real], 1) * w[:, None]])
                v = np.linalg.solve(X.T @ X + np.diag([1e-3, 1e-3, 0.02]), X.T @ np.r_[d.real, d.imag, -q[ok] * w])
                z1, turn = z1 + v[0] + 1j * v[1], turn * np.exp(1j * v[2])
            if len(u) >= 3:
                d = np.abs(z[u] - B[i[u]])
                out.append((float(fits(d, 0.7).sum() + EDGE * np.nansum(fits(q, 0.7))), float(fits(d, 0.7).sum()), len(u), float(np.sqrt((d ** 2).mean())), [(int(new[a_]), int(old[b_])) for a_, b_ in zip(u, i[u])], z1, float(np.angle(turn))))
        if not out:
            return None
        out.sort(key=lambda q: -q[0])
        best = out[0]
        other = max((q[0] for q in out[1:] if abs(q[5] - best[5]) > 0.5 * self.gap), default=0.0)
        full = n + EDGE * len(zn)
        self.report = best[0], best[2], n, best[3], other, best[1], full, best[6], abs(best[5] - A[c])
        return best[4] if best[0] > ENOUGH and best[0] > SHARE * full and best[0] > other + CLEAR else None

    def by_dashes(self):
        """The same with the dashes alone: enough where the road was drawn too badly for its edges to fit"""
        L, Q = self.L[:, 0] + 1j * self.L[:, 1], np.array(self.pose)
        s = np.cumsum(np.abs(self.way))
        k = self.near[:, 1].astype(int)
        good = (self.N >= 5) & (self.near[:, 0] < 14)
        new = np.nonzero(good & (s[k] > s[-1] - 65) & (s[-1] - self.last > -1))[0]
        turn = math.copysign(2 * math.pi, self.bent)
        old = np.nonzero(good & (s[k] < s[-1] - 100))[0]
        if len(new) < 6 or len(old) < 8:
            return None
        A, B = L[new], L[old]
        c = int(np.abs(A - A.mean()).argmin())
        out = []
        for j in np.nonzero(np.abs(B - A[c]) < 6 + 0.09 * s[-1])[0]:
            f0 = wrap(Q[k[old[j]], 2] - Q[k[new[c]], 2])                                # the car's own direction beside both dashes
            if abs(wrap(Q[k[new[c]], 2] - Q[k[old[j]], 2])) > 0.6 or abs(Q[k[new[c]], 2] - Q[k[old[j]], 2] - turn) > 0.9:
                continue
            best = None
            for f in np.arange(-0.24, 0.25, 0.04):
                z = B[j] + np.exp(1j * f) * (A - A[c])
                d = np.abs(z[:, None] - B).min(1)
                g = float(np.exp(-0.5 * (d / 0.9) ** 2).sum())
                if best is None or g > best[0]:
                    best = g, f
            z = B[j] + np.exp(1j * best[1]) * (A - A[c])
            for _ in range(4):
                D = np.abs(z[:, None] - B)
                i, b = D.argmin(1), D.argmin(0)
                u = np.nonzero((b[i] == np.arange(len(A))) & (D[np.arange(len(A)), i] < 0.4 * self.gap))[0]
                if len(u) < 4:
                    break
                a_, b_ = A[u], B[i[u]]
                q = (np.conj(a_ - a_.mean()) * (b_ - b_.mean())).sum()
                q = q / max(abs(q), 1e-9)
                z = b_.mean() + q * (A - a_.mean())
            if len(u) < 4:
                continue
            e = np.abs(z[u] - B[i[u]])
            out.append((float(np.exp(-0.5 * (e / 0.7) ** 2).sum()), len(u), float(np.sqrt((e ** 2).mean())), [(int(new[a]), int(old[b])) for a, b in zip(u, i[u])], z[c]))
        if not out:
            return None
        out.sort(key=lambda q: -q[0])
        best = out[0]
        other = max((q[0] for q in out[1:] if abs(q[4] - best[4]) > 0.5 * self.gap), default=0.0)
        self.report = best[0], best[1], len(new), best[2], other
        return best[3] if best[0] > 5.5 and best[0] > 0.55 * len(new) and best[0] > 1.35 * other else None

    def agreed(self, same):
        """Does by_walk() think so too, if only just? On a straight all dashes look alike, and one side of a road often looks like another one: alone, the two older ways were wrong on 26 of 160 made-up roads
        on which the car misjudged its bends"""
        if self.walked is None:
            return False
        clear, pairs, new, old = self.walked[:4]
        now, then = {int(q): i for i, q in enumerate(new)}, {int(q): i for i, q in enumerate(old)}
        q = [(now[a], then[b]) for a, b in same if a in now and b in then]
        if not q:
            return False
        u, j = np.array(q).T
        known = pairs[:, u] >= 0
        like = known.any(1) & ((pairs[:, u] == j).sum(1) >= 0.5 * np.maximum(known.sum(1), 1))
        return bool(like.any() and clear[like].max() > AGREED)

    def by_walk(self, tell=None):
        """The same, but walked back along the road piece by piece: what the car saw in the last lap may drift slowly against what it sees now. A long piece with a tight bend in it never fits as a whole,
        because the turning in that bend was misjudged; piece by piece it does. All possible places at once, a Kalman filter for each: where the car of now lies on the map of then, and turned by how much"""
        L, Q = self.L[:, 0] + 1j * self.L[:, 1], np.array(self.pose)
        s = np.cumsum(np.abs(self.way))
        k, end = self.near[:, 1].astype(int), s[-1]
        good = (self.N >= 3) & (self.near[:, 0] < 16)
        strong = self.ZW > 15
        new, old = np.nonzero(good & (s[k] > end - BACKWARDS))[0], np.nonzero(good & (s[k] < end - BEFORE))[0]
        zn, zo = np.nonzero(strong & (self.zlast > end - BACKWARDS))[0], np.nonzero(strong & (self.zlast < end - BEFORE))[0]
        self.walked = None
        if len(new) < 5 or len(old) < 5 or not len(zo):
            return None
        new = new[np.argsort(-s[k[new]])]
        B, so, th = L[old], s[k[old]], Q[k[old], 2]
        Zo, eo = self.Z[zo], self.along(zo)
        P0 = Q[-1, 0] + 1j * Q[-1, 1]
        start = []                                                                      # (old dash, turned by, picture of the car's place)
        for a in new[:3]:                                                               # one of the last dashes is one of the old ones
            f = wrap(th - Q[k[a], 2])
            ok = np.abs(Q[k[a], 2] - th - math.copysign(2 * math.pi, self.bent)) < 1.2
            for more in (-0.2, 0.0, 0.2):
                g = f[ok] + more
                start.append(np.stack([B[ok] + np.exp(1j * g) * (P0 - L[a]), g, so[ok] + end - s[k[a]]], 1))
        H = np.concatenate(start)
        if not len(H):
            return None
        z, f, at = H[:, 0], H[:, 1].real, H[:, 2].real                                  # where the car is on the old map, turned by, and at which way it was there
        z0 = z.copy()
        n = len(z)
        C = np.zeros((n, 3, 3))
        C[:, 0, 0] = C[:, 1, 1] = 1.0
        C[:, 2, 2] = 0.15 ** 2
        far_off = np.abs(z - P0) / (4.0 + 0.04 * end)
        G = -0.5 * far_off ** 2 - 0.5 * (wrap(f) / 0.20) ** 2                           # what speaks for every place: at first only that it is not too far from where the car believes to be
        hits, asked, pairs, walked = np.zeros(n, int), np.zeros(n, int), np.full((n, len(new)), -1), np.zeros(n)
        story, last = [], np.zeros(n, int)                                              # what spoke for it after every piece, and its last piece
        p, a = P0, Q[-1, 2]
        sn, se = s[k[new]], self.zlast[zn]
        for b in range(int(BACKWARDS / PIECE)):
            here = end - b * PIECE
            i = int(np.searchsorted(s, here))
            q, d = Q[min(i, len(Q) - 1), 0] + 1j * Q[min(i, len(Q) - 1), 1], Q[min(i, len(Q) - 1), 2] - a
            on = at - b * PIECE > 3.0                                                   # before its first dash the car had seen nothing
            if not on.any():
                break
            m = np.exp(1j * f) * (q - p)
            way = abs(q - p)
            z = np.where(on, z + m, z)
            F = np.zeros((n, 3, 3))
            F[:, 0, 0] = F[:, 1, 1] = F[:, 2, 2] = 1.0
            F[:, 0, 2], F[:, 1, 2] = -m.imag, m.real
            N = F @ C @ np.swapaxes(F, 1, 2)
            N[:, 0, 0] += (DRIFT[0][0] + DRIFT[0][1] * way) ** 2
            N[:, 1, 1] += (DRIFT[0][0] + DRIFT[0][1] * way) ** 2
            N[:, 2, 2] += (DRIFT[1][0] + DRIFT[1][1] * abs(d)) ** 2
            C = np.where(on[:, None, None], N, C)
            p, a = q, a + d
            walked[on] += way
            last[on] = b
            for u in np.nonzero((sn <= here + 0.5 * PIECE) & (sn > here - 0.5 * PIECE))[0]:
                v = np.exp(1j * f) * (L[new[u]] - p)
                e = B - (z + v)[:, None]
                j = np.abs(e).argmin(1)
                e = e[np.arange(n), j]
                J = np.zeros((n, 2, 3))
                J[:, 0, 0] = J[:, 1, 1] = 1.0
                J[:, 0, 2], J[:, 1, 2] = -v.imag, v.real
                S = J @ C @ np.swapaxes(J, 1, 2) + SAME[0] ** 2 * np.eye(2)
                inv = np.linalg.inv(S)
                y = np.stack([e.real, e.imag], 1)
                chi = np.einsum("ni,nij,nj->n", y, inv, y)
                w = -0.5 * chi - np.log(2 * math.pi * np.sqrt(np.linalg.det(S))) + 4.2
                hit = on & (np.abs(e) < 0.45 * self.gap) & (w > MISSED[0])
                K = C @ np.swapaxes(J, 1, 2) @ inv
                x = np.einsum("nij,nj->ni", K, y) * hit[:, None]
                z, f = z + x[:, 0] + 1j * x[:, 1], f + x[:, 2]
                C = np.where(hit[:, None, None], C - K @ J @ C, C)
                G += np.where(on, np.where(hit, w, MISSED[0]), 0.0)
                hits += hit
                asked += on
                pairs[hit, u] = j[hit]
            E = np.nonzero((se <= here + 0.5 * PIECE) & (se > here - 0.5 * PIECE))[0]
            for u in zn[E[:: max(len(E) // 6, 1)]]:
                v = np.exp(1j * f) * (self.Z[u] - p)
                g = np.exp(1j * f) * self.along(np.array([u]))[0]
                r = (z + v)[:, None] - Zo
                x, y = np.abs((r * np.conj(eo)).real), (r * np.conj(eo)).imag
                c = np.where((x < 0.75 * LINE) & (np.abs((g[:, None] * np.conj(eo)).real) > 0.8), np.abs(y), 99.0)
                j = c.argmin(1)
                ok = on & (c[np.arange(n), j] < 2.0)
                y, o = -y[np.arange(n), j], 1j * eo[j]                                  # so far across the old edge it has to move
                J = np.stack([o.real, o.imag, (1j * v * np.conj(o)).real], 1)
                S = np.einsum("ni,nij,nj->n", J, C, J) + SAME[1] ** 2
                w = EDGE * (-0.5 * y * y / S - 0.5 * np.log(2 * math.pi * S) + 2.3)
                hit = ok & (w > MISSED[1])
                K = np.einsum("nij,nj->ni", C, J) / (S + SAME[1] ** 2 * (1 / EDGE - 1))[:, None] * hit[:, None]
                z, f = z + (K[:, 0] + 1j * K[:, 1]) * y, f + K[:, 2] * y
                C = C - np.einsum("ni,nj->nij", K, np.einsum("ni,nij->nj", J, C))
                G += np.where(on, np.where(hit, w, MISSED[1]), 0.0)
            story.append(G.copy())
        if not story:
            return None
        # Two places are compared over the pieces that both have: one that lies a dash further along the road of then finds a dash more for nothing, for the dashes come one after the other everywhere
        story = np.array(story)
        m = np.minimum(last[:, None], last)
        i = np.arange(n)
        ahead = story[m, i[:, None]] - story[m, i]                                      # so much more speaks for the first place than for the second one
        both = (pairs[:, None] >= 0) & (pairs >= 0)
        others = ((pairs[:, None] == pairs) & both).sum(2) < 0.5 * np.maximum(both.sum(2), 1)       # the same dash lies on another one
        clear = np.where(others, ahead, 99.0).min(1)
        self.walked = clear, pairs, new, old, G, walked, hits, asked
        best = int((clear + 1e-3 * G).argmax())
        if tell is not None:
            tell.append((float(G[best]), float(G[best] - clear[best]), int(hits[best]), len(new), float(walked[best]), abs(z0[best] - P0), float(wrap(H[best, 1].real)), float(at[best]), int(asked[best]), float(f[best] - H[best, 1].real)))
        same = [(int(new[u]), int(old[j])) for u, j in enumerate(pairs[best]) if j >= 0]
        far = walked[best]
        return same if far >= LONG and G[best] > SURE + SURE_CM * far and clear[best] > SURER and hits[best] >= max(0.75 * asked[best], 5) else None

    # ---- the camera
    def tilt(self, hope):
        """How does the camera sit today? A knock turns it by a degree or two, and then every dash seems to be a third nearer. A dash that is far away comes nearer by exactly as many cm as one
        that is close by: only with the right tilt do both say the same way; and only if it is not turned sideways the same is true on the left and on the right. hope: what was believed before.
        Bit by bit; then self.up = so much further up it looks than LENS says, so much more it is turned to the side, how unsure the first is, so much longer the way is than was believed (rad, rad, rad, times)"""
        self.free, self.hope, self.up = ((1.0, SCALE_ERR[1]), UPWARDS, SIDEWAYS), hope, NOT_YET
        self.wish, self.yaw = (-LENS[7], ASKEW), 0.0                                 # it moves the way it looks: that is what is believed before anything is measured
        if not self.ready():
            return
        yield from self.fit([], (3, 3))
        self.up = float(self.f[2]), float(self.f[3]), math.sqrt(max(float(np.linalg.inv(self.HB)[-2, -2]), 0.0)), float(np.clip(1 + self.f[0], 0.6, 1.7))

    def bare(self):
        """Only what again_through() needs, for the other process"""
        V = Survey(self.gap)
        V.t, V.way, V.turn, V.how, V.raw, V.lines, V.err, V.open = self.t, self.way, self.turn, self.how, self.raw, self.lines, self.err, self.open
        return V
    def again_through(self, V, scale):
        """The same pictures once more, through the lens as it is now; the way read from the floor is as much longer. Goes into the empty survey V"""
        V.open = self.open
        for k in range(len(self.t)):
            V.add(self.t[k], self.way[k] * scale, self.turn[k], self.raw[k], self.lines[k], self.how[k][2] < 0.03, self.err[k])
            if k % 4 == 3:
                yield

    # ---- everything together
    def ready(self):
        """Did it see anything that can be worked with: a dash in some pictures, and a piece of a solid line?"""
        return bool((self.N >= 4).any() and self.ink and np.bincount([j for _, _, j in self.ink]).max() >= 6)

    def fit(self, same, steps=(3, 3, 4)):
        """All places of the car, all dashes and all pieces of the solid lines at once. same = [(dash, dash)]: these are one. A bit of work with every step"""
        if same:
            self.cut(int(self.near[[b for _, b in same], 1].min()))
        n, who = len(self.pose), np.arange(len(self.L))
        for a, b in same:
            who[a] = b
        P, Z, f, self.yaw = np.array(self.pose), np.zeros(n), np.zeros(4), 0.0
        way, turn, how = np.array(self.way), np.array(self.turn), np.array(self.how)
        keep = np.bincount(who, self.N, len(who)) >= 4
        L = self.L.copy()
        K0, V0, U0 = (np.array(q) for q in zip(*self.pair))
        O0 = np.array([self.obs[k][v] for k, v in zip(K0, V0)])
        if same:
            P = self.bent_round(P, same, how)
            x, y = self.worlds(P[K0], O0[:, 2] + AHEAD, O0[:, 3])
            g = 1 / spread(np.hypot(O0[:, 2], O0[:, 3])) ** 2
            s = np.maximum(np.bincount(U0, g, len(L)), 1e-9)
            L = np.where((s > 1e-6)[:, None], np.stack([np.bincount(U0, g * x, len(L)), np.bincount(U0, g * y, len(L))], 1) / s[:, None], L)
            yield
        S0 = np.sqrt(PIXEL ** 2 + INK ** 2 * (self.pixels(O0[:, 2], O0[:, 3]) ** 2).sum(2))
        E0 = np.array([q for q, _, _ in self.ink])
        Q0 = np.concatenate(self.solid)[np.r_[0, np.cumsum([len(q) for q in self.solid])][E0] + np.array([q for _, q, _ in self.ink])]
        W0 = 1 / self.doubt(Q0) ** 2
        J0 = np.array([q for _, _, q in self.ink])                                   # on which piece every point lies
        yield
        for part, count in enumerate(steps):
            if part:                                                                # dashes that now lie on each other are one; the same with the lines
                who = self.merge(who, L)
                keep = np.bincount(who, self.N, len(who)) >= 4
                J0 = yield from self.again(P, E0, Q0, W0, J0)
            u = who[U0]
            ok = keep[u]
            ids, U = np.unique(u[ok], return_inverse=True)
            K, O, S, M = K0[ok], O0[ok, :2], S0[ok], L[ids].copy()
            on = J0 >= 0
            on[on] = np.bincount(J0[on])[J0[on]] >= 6
            _, J = np.unique(J0[on], return_inverse=True)
            for _ in range(count):
                yield from self.step(P, Z, f, M, way, turn, how, K, U, O, S, E0[on], J, Q0[on], W0[on])
            L[ids] = M
            L = L[who]
        z = np.exp(1j * P[:, 2])                                                    # the car points where it drives, not where the camera looks; the camera stays where it is
        P[:, 2] -= self.yaw
        z = AHEAD * (z - np.exp(1j * P[:, 2]))
        P[:, 0], P[:, 1] = P[:, 0] + z.real, P[:, 1] + z.imag
        self.who, self.ids, self.P, self.M, self.f = who, ids, P, M, f

    @staticmethod
    def worlds(P, x, y):
        """world() for many places at once"""
        c, s = np.cos(P[:, 2]), np.sin(P[:, 2])
        return P[:, 0] + c * x - s * y, P[:, 1] + s * x + c * y

    def bent_round(self, P, same, how):
        """The start for fit(): the way of the car is bent so that the dashes of now lie on those of a lap ago, every step of it a little.
        Without that they begin up to 40 cm apart, and what lies so far off counts as something else: the first rounds hardly pull it together, and the road stays bent wrongly"""
        p, h, L, m = P[:, 0] + 1j * P[:, 1], P[:, 2], self.L[:, 0] + 1j * self.L[:, 1], len(P) - 1
        A, B = np.array(same).T
        ka, kb = self.near[A, 1].astype(int), self.near[B, 1].astype(int)
        za, zb = (L[A] - p[ka]) * np.exp(-1j * h[ka]), (L[B] - p[kb]) * np.exp(-1j * h[kb])       # the dashes as the car saw them from there
        a = np.diff(h)
        d = np.diff(p) * np.exp(-1j * (h[:-1] + 0.5 * a))
        much = np.r_[0.5 * how[1:, 0], 0.5 * how[1:, 1], np.full(m, 0.004), SCALE_ERR[0], 0.03] ** 2
        x, k = np.zeros(3 * m + 2), np.arange(m)
        on = (k >= kb[:, None]) & (k < ka[:, None])                                     # what happened between both looks
        for _ in range(8):
            turn = a * (1 + x[-1]) + x[2 * m:3 * m]
            h1 = h[0] + np.r_[0, np.cumsum(turn)]
            u = np.exp(1j * (h1[:-1] + 0.5 * turn))
            p1 = p[0] + np.r_[0, np.cumsum((d * (1 + x[-2]) + x[:m] + 1j * x[m:2 * m]) * u)]
            now = p1[ka] + np.exp(1j * h1[ka]) * za
            e = now - p1[kb] - np.exp(1j * h1[kb]) * zb
            T = on * 1j * (now[:, None] - 0.5 * (p1[:-1] + p1[1:]))                     # turned a little more there, the dash of now moves so
            J = np.concatenate([on * u, on * 1j * u, T, (on * d * u).sum(1)[:, None], (T * a).sum(1)[:, None]], 1)
            J = np.r_[J.real, J.imag]
            S = (J * much) @ J.T + 0.36 * np.eye(len(J))
            x = much * (J.T @ np.linalg.solve(S, J @ x - np.r_[e.real, e.imag]))
        return np.stack([p1.real, p1.imag, h1], 1)

    def pieces(self, P, E, Q, w, J, m=0):
        """Where the points on the solid lines lie on the map now, and the pieces they make: points, direction at every point (squared), middle and direction of the pieces"""
        f = np.exp(1j * P[E, 2])
        W, e = P[E, 0] + 1j * P[E, 1] + f * (Q[:, 2].real + AHEAD + 1j * Q[:, 3].real), (f * Q[:, 4]) ** 2
        ok = J >= 0
        m = max(m, int(J.max()) + 1)
        s = np.maximum(np.bincount(J[ok], w[ok], m), 1e-9)
        Z = (np.bincount(J[ok], w[ok] * W[ok].real, m) + 1j * np.bincount(J[ok], w[ok] * W[ok].imag, m)) / s
        d = np.bincount(J[ok], w[ok] * e[ok].real, m) + 1j * np.bincount(J[ok], w[ok] * e[ok].imag, m)
        return W, e, Z, np.sqrt(d / np.maximum(np.abs(d), 1e-9))

    def again(self, P, E, Q, w, J):
        """Which point lies on which piece, once more: pieces that now lie on each other are one"""
        W, e, Z, T = self.pieces(P, E, Q, w, J)
        c, stay = np.bincount(J[J >= 0], minlength=len(Z)), []
        for j in np.nonzero(c >= 4)[0].tolist():
            if stay:
                q = np.array(stay)
                d = (Z[j] - Z[q]) * np.conj(T[q])
                if ((np.abs(d.real) < 0.6 * LINE) & (np.abs(d.imag) < 1.2) & (np.abs((T[j] * np.conj(T[q])).real) > 0.87)).any():
                    continue
            stay.append(j)
        yield
        Z, T, out = Z[stay], T[stay], np.full(len(W), -1)
        for a in range(0, len(W), 1000):
            d = (W[a:a + 1000, None] - Z) * np.conj(T)
            x, y = np.abs(d.real), np.abs(d.imag)
            d = np.where((x < 0.75 * LINE) & (y < ACROSS) & ((e[a:a + 1000, None] * np.conj(T * T)).real > 0.5), x + 2 * y, 99.0)
            i = d.argmin(1)
            out[a:a + 1000] = np.where(d[np.arange(len(d)), i] < 99, i, -1)
            yield
        return out

    def cut(self, k, more=45.0):
        """Forget what was long before picture k: only one lap is needed, and before it the car may have been carried"""
        s = np.cumsum(np.abs(self.way))
        a = int(np.searchsorted(s, s[k] - more))
        if a < 10:
            return
        for q in ("t", "way", "turn", "how", "pose", "obs", "lines", "solid", "err", "middle", "raw"):
            setattr(self, q, getattr(self, q)[a:])
        self.pair, self.ink = ([(i - a, u, w) for i, u, w in q if i >= a] for q in (self.pair, self.ink))
        self.N = np.bincount([w for _, _, w in self.pair], minlength=len(self.L))
        self.near = self.near - np.array([0.0, a])

    def mark(self):
        """The survey as it is now, for back_to()"""
        return [(q, len(getattr(self, q))) for q in GROWS], {q: getattr(self, q).copy() for q in MOVES}, (self.gone, self.gap, self.bent), self

    def back_to(self, mark, t):
        """The car left the road and was pulled back: nothing that was seen since mark() counts, only where it stands now"""
        n, places, (gone, gap, bent), who = mark
        if who is not self or len(self.t) <= n[0][1]:
            return
        (x0, y0, a0), (x1, y1, a1) = self.pose[n[0][1] - 1], self.pose[-1]
        for q, k in n:
            del getattr(self, q)[k:]
        for q, z in places.items():
            setattr(self, q, z.copy())
        self.gone, self.gap, self.bent = gone, gap, bent
        d = complex(x1 - x0, y1 - y0) * complex(math.cos(a0), -math.sin(a0))         # ahead + 1j left of where it was
        k = 1 if d.real >= 0 else -1
        side = 2 * math.atan2(k * d.imag, k * d.real)                                # one bend forwards or backwards that ends there, and then the rest of the turning
        self.add(t, k * abs(d), side, (), (), True, 0.5 + 0.05 * abs(d))
        self.add(t, 0.0, a1 - a0 - side, (), (), True, 0.5)

    def merge(self, who, L):
        """Dashes from both laps that lie nearer to each other than any two real ones"""
        i = np.nonzero((who == np.arange(len(who))) & (self.N >= 3) & (self.near[:, 1] >= 0))[0]
        if not len(i):
            return who
        s = np.zeros(len(who))
        s[i] = np.cumsum(np.abs(self.way))[self.near[i, 1].astype(int)]
        z = L[i, 0] + 1j * L[i, 1]
        D = np.abs(z[:, None] - z) + 99.0 * (np.abs(s[i][:, None] - s[i]) < 60)
        a = D.argmin(1)
        for q in np.nonzero((a[a] == np.arange(len(i))) & (D[np.arange(len(i)), a] < 0.33 * self.gap))[0]:
            if s[i[q]] > s[i[a[q]]]:
                who[who == i[q]] = i[a[q]]
        return who

    @staticmethod
    def pixels(x, y):
        """How many pixels a point moves in the picture for every cm on the floor: [[column by ahead, by left], [row by ahead, by left]]"""
        a, b, c = np.array(picture(x, y)), np.array(picture(x + 0.05, y)), np.array(picture(x, y + 0.05))
        return np.stack([(b - a).T, (c - a).T], 2) / 0.05

    def step(self, P, Z, f, M, way, turn, how, K, U, O, S, E, J, Q, W):
        """One round of least squares (changes P, Z, f, M). The places of the car hang together like a chain: they are worked out one after the other; the dashes, the pieces of the solid lines
        (each only to its side) and f at the end. K U O S: picture, dash, where in the picture, how exact; E J Q W: picture, piece, point on a line, weight"""
        n, m, l, (wide, tilt, roll) = len(P), len(M), int(J.max()) + 1, self.free
        B = 2 * m + l + 5                                                           # the last five: how far beside its way the camera looks; f
        D, N, C, b = np.zeros((n, 4, 4)), np.zeros((n, 4, 4)), np.zeros((n, 4, B)), np.zeros((n, 4))
        HB, bB = np.zeros((B, B)), np.zeros(B)
        # from picture to picture
        w, a = way[1:] * (1 + f[0]), turn[1:] * (1 + f[1])
        h = P[:-1, 2] + 0.5 * a
        c, s = np.cos(h), np.sin(h)
        ex, ey = P[1:, 0] - P[:-1, 0], P[1:, 1] - P[:-1, 1]
        e1, e2, e3 = c * ex + s * ey - w, -s * ex + c * ey + self.yaw * w, wrap(P[1:, 2] - P[:-1, 2] - a)
        G = np.zeros((n - 1, 3, 11))                                                # x y direction nod of one place, of the next one, f, beside its way
        G[:, 0, 0], G[:, 0, 1], G[:, 0, 4], G[:, 0, 5], G[:, 0, 2] = -c, -s, c, s, e2
        G[:, 1, 0], G[:, 1, 1], G[:, 1, 4], G[:, 1, 5], G[:, 1, 2] = s, -c, -s, c, -(w + e1)
        G[:, 2, 2], G[:, 2, 6], G[:, 2, 9] = -1, 1, -turn[1:]
        G[:, 0, 8], G[:, 0, 9], G[:, 1, 9] = -way[1:], e2 * 0.5 * turn[1:], -(w + e1) * 0.5 * turn[1:]
        G[:, 1, 8], G[:, 1, 10] = self.yaw * way[1:], w
        G /= how[1:, :, None]
        e = np.stack([e1, e2, e3], 1) / how[1:]
        A, g = np.einsum("kia,kib->kab", G, G), np.einsum("kia,ki->ka", G, e)
        D[:-1] += A[:, :4, :4]
        D[1:] += A[:, 4:8, 4:8]
        N[:-1] = A[:, :4, 4:8]
        C[:-1, :, -4:-2] += A[:, :4, 8:10]
        C[1:, :, -4:-2] += A[:, 4:8, 8:10]
        C[:-1, :, -5] += A[:, :4, 10]
        C[1:, :, -5] += A[:, 4:8, 10]
        b[:-1] += g[:, :4]
        b[1:] += g[:, 4:8]
        HB[-4:-2, -4:-2] = A[:, 8:10, 8:10].sum(0) + np.diag([1 / wide[0] ** 2, 1 / wide[1] ** 2])
        bB[-4:-2] = g[:, 8:10].sum(0) + f[:2] / np.array(wide) ** 2
        HB[-5, -5], bB[-5] = A[:, 10, 10].sum() + 1 / self.wish[1] ** 2, g[:, 10].sum() + (self.yaw - self.wish[0]) / self.wish[1] ** 2
        HB[-5, -4:-2] = HB[-4:-2, -5] = A[:, 10, 8:10].sum(0)
        HB[-2, -2], bB[-2] = n / NOD ** 2 + 1 / tilt ** 2, -(Z - f[2]).sum() / NOD ** 2 + (f[2] - self.hope[0]) / tilt ** 2
        HB[-1, -1], bB[-1] = 1 / roll ** 2, (f[3] - self.hope[1]) / roll ** 2
        D[:, 3, 3] += 1 / NOD ** 2
        b[:, 3] += (Z - f[2]) / NOD ** 2
        C[:, 3, -2] -= 1 / NOD ** 2
        D[0, range(3), range(3)] += 1e6
        # the dashes
        c, s = np.cos(P[K, 2]), np.sin(P[K, 2])
        dx, dy = M[U, 0] - P[K, 0], M[U, 1] - P[K, 1]
        x, y = np.maximum(c * dx + s * dy - AHEAD, 1.5), -s * dx + c * dy            # the dash as the lens should see it: cm ahead, cm left
        u, v = picture(x, y)
        T = self.pixels(x, y)
        R = np.stack([LENS[3] - v, u - LENS[2]], 1)                                 # how it moves when the camera turns sideways
        e = np.stack([u, v + LENS[0] * Z[K]], 1) + f[3] * R - O
        q = ((e / S) ** 2).sum(1)
        g = 1 / (1 + q / 4) / S.T ** 2                                              # what lies far off counts little: it was something else
        A = T @ np.stack([np.stack([c, s], 1), np.stack([-s, c], 1)], 1)            # map -> car -> picture
        X = np.zeros((len(K), 2, 4))
        X[:, :, :2] = -A
        X[:, :, 2] = (T @ np.stack([y, -(x + AHEAD)], 1)[:, :, None])[:, :, 0]
        X[:, 1, 3] = LENS[0]
        G = X * g.T[:, :, None]
        np.add.at(D, K, np.einsum("kia,kib->kab", X, G))
        np.add.at(b, K, np.einsum("kia,ki->ka", G, e))
        np.add.at(C[:, :, -1], K, np.einsum("kia,ki->ka", G, R))
        X = np.einsum("kia,kib->kab", G, A)
        G = np.einsum("kia,ki,kib->kab", A, g.T, A)
        for q in (0, 1):
            np.add.at(C, (K[:, None], np.arange(4)[None], (2 * U + q)[:, None]), X[:, :, q])
            np.add.at(bB, 2 * U + q, (A[:, :, q] * g.T * e).sum(1))
            for r in (0, 1):
                HB[2 * np.arange(m) + q, 2 * np.arange(m) + r] += np.bincount(U, G[:, q, r], m) + 1e-9 * (q == r)
            across = np.bincount(U, (A[:, :, q] * g.T * R).sum(1), m)
            HB[2 * np.arange(m) + q, -1] += across
            HB[-1, 2 * np.arange(m) + q] += across
        HB[-1, -1] += (g.T * R * R).sum()
        bB[-1] += (g.T * R * e).sum()
        yield
        # the solid lines: only how far a point is beside its piece counts
        p, _, mid, t = self.pieces(P, E, Q, W, J, l)
        c, s, t = np.cos(P[E, 2]), np.sin(P[E, 2]), t[J]
        p = mid[J] + t * ((p - mid[J]) * np.conj(t)).real - (P[E, 0] + 1j * P[E, 1])
        x, y = np.maximum(c * p.real + s * p.imag - AHEAD, 1.5), -s * p.real + c * p.imag
        u, v = picture(x, y)
        T = self.pixels(x, y)
        a = (T @ np.stack([c * t.real + s * t.imag, -s * t.real + c * t.imag], 1)[:, :, None])[:, :, 0]
        a = np.stack([-a[:, 1], a[:, 0]], 1) / np.hypot(a[:, 0], a[:, 1])[:, None]  # the direction across the line in the picture
        R = a[:, 0] * (LENS[3] - v) + a[:, 1] * (u - LENS[2])
        e = a[:, 0] * (u - Q[:, 0].real) + a[:, 1] * (v + LENS[0] * Z[E] - Q[:, 1].real) + f[3] * R
        up, a = a[:, 1] * LENS[0], (a[:, None] @ T)[:, 0]                            # how e changes by the nod; for every cm on the floor
        q = PIXEL ** 2 + INK ** 2 * (a ** 2).sum(1)
        g = LINE_W / (1 + e * e / q / 4) / q
        X = np.stack([a[:, 1] * s - a[:, 0] * c, -a[:, 0] * s - a[:, 1] * c, a[:, 0] * y - a[:, 1] * (x + AHEAD), up], 1)
        h = X[:, 0] * t.imag - X[:, 1] * t.real                                     # if the piece moves to its left
        for q in range(4):
            b[:, q] += np.bincount(E, X[:, q] * g * e, n)
            for r in range(4):
                D[:, q, r] += np.bincount(E, X[:, q] * g * X[:, r], n)
        np.add.at(C, (E[:, None], np.arange(4)[None], (2 * m + J)[:, None]), X * (g * h)[:, None])
        HB[range(2 * m, 2 * m + l), range(2 * m, 2 * m + l)] += np.bincount(J, g * h * h, l) + 1e-6
        bB[2 * m:2 * m + l] += np.bincount(J, g * h * e, l)
        across = np.bincount(J, g * h * R, l)
        HB[2 * m:2 * m + l, -1] += across
        HB[-1, 2 * m:2 * m + l] += across
        for q in range(4):
            C[:, q, -1] += np.bincount(E, X[:, q] * g * R, n)
        HB[-1, -1] += (g * R * R).sum()
        bB[-1] += (g * R * e).sum()
        yield
        Y, w, inv, F = np.empty((n, 4, B)), np.empty((n, 4)), np.empty((n, 4, 4)), np.empty((n, 4, 4))
        for k in range(n):                                                          # forward
            if k:
                T = F[k - 1].T
                D[k] -= T @ F[k - 1]
                C[k] -= T @ Y[k - 1]
                b[k] -= T @ w[k - 1]
            inv[k] = np.linalg.inv(np.linalg.cholesky(D[k]))
            Y[k], w[k], F[k] = inv[k] @ C[k], inv[k] @ b[k], inv[k] @ N[k]
            if k % 75 == 74 or k == n - 1:
                a = k // 75 * 75
                R = Y[a:k + 1].reshape(-1, B)
                HB -= R.T @ R
                bB -= R.T @ w[a:k + 1].ravel()
                yield
        d = -np.linalg.solve(HB, bB)
        self.HB = HB
        yield
        r, x = -w - Y @ d, np.empty((n, 4))
        x[-1] = inv[-1].T @ r[-1]
        for k in range(n - 2, -1, -1):                                              # and back
            x[k] = inv[k].T @ (r[k] - F[k] @ x[k + 1])
        P += x[:, :3]
        Z += x[:, 3]
        M += d[:2 * m].reshape(-1, 2)
        f += d[-4:]
        self.yaw += float(d[-5])
        self.change = float(np.abs(x[:, :2]).max())
        yield