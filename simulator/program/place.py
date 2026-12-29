"""Where is the car on the road it has learned?  It only knows the ring that lane.py made from the car's own pictures; no board is stored.  25 Dec 2026.

On a straight all dashes look the same, so one belief can slip by a whole dash and never notice. Here many guesses live at once ("the car could be here,
pointing there"). They move as far as the floor says the car drove, and turn as far as the walls say. Every picture says which guesses fit: the dashes and solid
lines it shows must lie on those of the ring. In every picture some guesses also hop one, two or three dashes on or back, with a small weight: so the
neighbours are always looked at, and the first bend that comes into view decides.

    ring = Ring(q, size, S, line, left, right, ghost)      q = places of the dashes (complex, cm) in driving order, size = cm along the road of each, S = lap (cm); line = the middle line, points at equal steps;
                                                left, right = distance to the solid lines at equal steps, nan = not seen there; ghost = which of the dashes nobody ever saw: the ring waits for the real ones there
    p = Place(ring, start)                      start = (x, y, direction, speed, strength left, strength right, trim, how sure along the road in cm), or None: somewhere on this road
    p.command(t, steer_byte, gas_byte)          every command that is sent
    p.see(t, dashes, lines, turn, way)          every picture: dashes [(u, v, scale, length, ink)], lines [(u, v)], turn = rad since the last picture (+ = left) or None, way = cm on the floor or None
    p.X, p.at, p.off, p.sure, p.lost, p.quality
    p.front, p.back                             so many cm further on / back the car could also be (0 = no other group of guesses with more than 8 %)"""
import math

import cv2
import numpy as np

import lane as ln                                                                   # numbers of this car (used only when running, so lane.py may import this file)

G, EDGE = 0.25, 24.0                                                                # pictures of the road: cm a cell, margin
FINE = 0.05                                                                         # they hold the distance to the next dash / line in steps of so many cm
R_AT = np.array([6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0, 28.0, 32.0, 37.0])         # classes of distance from the camera
OUTLIER = np.array([0.05, 0.05, 0.05, 0.06, 0.08, 0.12, 0.17, 0.25, 0.35, 0.45, 0.50])       # so many of them are nothing (measured on real films): far away nearly half
HOLE, ONLINE, OUTSIDE = 253, 254, 255                                               # special cells: a dash in a hole of the ring; a "dash" that is a piece of a solid line; where the ring has never looked
LITTLE = {HOLE: 0.25, ONLINE: 0.35, OUTSIDE: 0.45}                                  # they say little: this share of the worst note
N, N_HOP, N_ALL = 700, 250, 3600                                                    # guesses that stay, that hop, and that start all over the road
HOP, HOP_VIEW = 0.002, 22.0                                                         # chance of a hop in one picture; the dashes up to so many cm ahead stay where they are in the picture
LOOK, N_LOOK, N_AROUND, AROUND, REACH = 0.6, 3000, 150, 0.01, (9.0, 7.0, 0.6)         # the pictures fit worse than this: so many guesses all around the place, the ones that fit best stay, with this weight together; so far along, aside (cm), turned (rad)
TWIST, TWIST_S = 0.06, 0.4                                                          # furniture near the board makes the walls turn more or less than the car, for a while: share of the turning, for so long
TURN_ERR = 0.010, 0.04                                                              # what else is not known about the turning in one picture: rad, share of it
ODD, ODD_ERR = 0.08, 0.05                                                            # now and then one picture of the walls is quite wrong (up to 15 degrees): so far from what the steering makes of it (rad), every third guess does not believe it, and what these are unsure of
SLIDE, BLIND, ASIDE = 0.9, 3.5, 0.6                                                  # what is not known about the way: along the road when the floor was read, when it was not, to the side (cm per root second)
UNSURE, WIDER = 0.7, 4.0                                                            # ... and so much of what moved.py says about its own error; every 12th guess doubts so much more than the others
BETA = 0.35                                                                         # which group is right: pictures one after the other make the same mistakes, so each one counts only so much
GONE = 9.5                                                                          # so far beside the middle (cm) the car is not on this road any more
KNEE = 1.5                                                                          # ... but a picture that speaks clearly (a bend in view) counts fully beyond this
POWER_D, POWER_L, FULL = 0.45, 0.16, 6.0                                            # one dash / one point of a line counts so much (neighbours are not independent); at most so many whole ones a picture


class Ring:
    def __init__(self, q, size, S, line, left, right, ghost=None, wide=False):
        self.q = q = np.asarray(q, complex)
        self.wider = wide                                                            # a road with more room than usual on a side
        real = np.ones(len(q), bool) if ghost is None or np.sum(~np.asarray(ghost, bool)) < 8 else ~np.asarray(ghost, bool)
        self.size, self.line, self.S = np.r_[0.0, size], np.r_[line, line[:1]], float(S)          # cm 0 is the last dash
        self.gap, self.n = float(np.median(np.diff(self.size))), len(q)
        self.m = int(round(self.S / 0.5))
        self.step = self.S / self.m
        g = np.arange(self.m) * self.step
        self.mid = self.point(g)
        h = self.point(g + 1.0) - self.point(g - 1.0)
        self.head = h / np.abs(h)
        self.x0, self.y0 = self.mid.real.min() - EDGE, self.mid.imag.min() - EDGE
        self.w, self.h = int((np.ptp(self.mid.real) + 2 * EDGE) / G) + 1, int((np.ptp(self.mid.imag) + 2 * EDGE) / G) + 1
        c = self._cells(self.mid)
        z = np.full((self.h, self.w), 255, np.uint8)
        z[c[:, 1], c[:, 0]] = 0
        _, lab = cv2.distanceTransformWithLabels(z, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        back = np.zeros(lab.max() + 1, np.int32)
        back[lab[c[:, 1], c[:, 0]]] = np.arange(self.m)
        self.near = back[lab].ravel()                                               # nearest point of the middle line for every cell
        s, self.holes = [], []                                                       # a hop: to the same place beside another dash; dashes that were missed in the first lap are counted too
        for a, b in zip(self.size[:-1], self.size[1:]):
            k = max(1, int(round((b - a) / self.gap))) if b - a > 1.55 * self.gap else 1
            s += [a + (b - a) * (j + 1) / k for j in range(k)]
            if k > 1:
                self.holes.append((a, b))
        i = np.nonzero(real)[0]
        for a, b in zip(i, np.r_[i[1:], i[0] + len(q)]):                             # made-up dashes between two real ones: a hole too
            if b - a > 1:
                self.holes.append((self.size[a + 1], self.size[b % len(q) + 1] + (self.S if b >= len(q) else 0.0)))
        s = np.array(s)
        self.cm = np.r_[s[-5:] - self.S, s, s[:4] + self.S]
        self.num = np.arange(len(self.cm), dtype=float)
        self.maps = np.zeros((3, self.h * self.w), np.uint8)
        self.maps[0] = self._far(q[real], False)
        self.maps[2] = self._far(self.mid, True)
        dim = np.zeros((self.h, self.w), np.uint8)
        for a, b in self.holes:                                                      # there are dashes in a hole too, but nobody knows where: neither good nor bad
            c = self._cells(self.point(np.arange(a + 0.55 * self.gap, b - 0.55 * self.gap + 0.3, 0.5))).astype(np.int32)
            cv2.polylines(dim, [c.reshape(-1, 1, 2)], False, 1, int(6.0 / G))
        self.hole = (dim.ravel() > 0) & (self.maps[0] * FINE > 0.35 * self.gap)
        self.lines(left, right)

    @staticmethod
    def turned_round(q, size, S, line, left, right, ghost):
        """What Ring() needs for the same road driven against its direction"""
        back = lambda a: np.r_[a[-2::-1], a[-1:]]                                    # the last dash is cm 0 both ways round
        return back(q), np.r_[S - size[-2::-1], S], S, np.roll(line[::-1], 1), right[::-1], left[::-1], back(ghost)

    def room(self, d, i):
        """So far beside the middle, at piece i of the ring, the car may be (cm; d > 0: on the left side): 7, and on a side with more room than usual so much more"""
        return 7.0 + self.more[np.where(np.asarray(d) > 0, 0, 1), i]

    def lines(self, left, right):
        """The solid lines (again): distance from the middle at equal steps along the lap, nan = not seen there"""
        g, z, dim = np.arange(self.m) / self.m, np.full((self.h, self.w), 255, np.uint8), np.zeros((self.h, self.w), np.uint8)
        self.more = np.zeros((2, self.m))                                            # for room(): 0 on every usual road
        for d, sign in ((left, 1j), (right, -1j)):
            d = np.asarray(d, float)
            c = np.arange(len(d)) / len(d)
            ok = np.isfinite(d)
            if ok.sum() < 2:
                continue
            v = np.interp(g, np.r_[c[ok][-1] - 1, c[ok], c[ok][0] + 1], np.r_[d[ok][-1], d[ok], d[ok][0]])
            if self.wider:
                self.more[int(sign == -1j)] = np.maximum(v - ln.USUAL, 0.0)
            k = ok[np.minimum((g * len(d)).round().astype(int), len(d) - 1) % len(d)]
            k = k | (np.convolve(np.r_[k[-10:], k, k[:10]], np.ones(21), "valid") > 9)              # small holes are filled
            P = self._cells(self.mid + sign * self.head * v)
            for i in range(self.m):
                a, b = P[i], P[(i + 1) % self.m]
                if k[i]:
                    cv2.line(z, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 0, 1)
            A, B = self._cells(self.mid + sign * self.head * (v - 1.5)), self._cells(self.mid + sign * self.head * (v + 5.0))
            for i in np.nonzero(~k)[0]:
                cv2.line(dim, (int(A[i, 0]), int(A[i, 1])), (int(B[i, 0]), int(B[i, 1])), 1, 5)
        far = np.minimum(cv2.distanceTransform(z, cv2.DIST_L2, 5).ravel() * G / FINE, 250)
        road = self.maps[2] * FINE                                                   # distance from the middle line
        self.maps[1] = np.where((dim.ravel() > 0) & (far * FINE > 1.0) | (road > 5.2) & (far * FINE > 3.0), OUTSIDE, far)       # a line may be there, nobody has looked; on the road itself there is none
        on = (far * FINE < 1.0) & (road > 3.5)
        d = self.maps[0]
        d[self.hole & (d < HOLE)] = HOLE
        d[(road > 5.0) & (d * FINE > 2.0)] = OUTSIDE
        d[on & (d * FINE > 1.5)] = ONLINE
        self.maps[2][on] = ONLINE

    def add(self, z):
        """A dash that was missed in the first lap, seen now"""
        a, b, k = int((z.real - self.x0) / G + 0.5), int((z.imag - self.y0) / G + 0.5), int(0.55 * self.gap / G)
        a0, a1, b0, b1 = max(a - k, 0), min(a + k + 1, self.w), max(b - k, 0), min(b + k + 1, self.h)
        m = self.maps[0].reshape(self.h, self.w)[b0:b1, a0:a1]
        d = np.hypot(np.arange(b0, b1)[:, None] - b, np.arange(a0, a1)[None] - a) * G
        m[:] = np.where(d < 0.55 * self.gap, np.minimum(m, np.minimum(d / FINE, 250).astype(np.uint8)), m)

    def _cells(self, z):
        return np.stack([np.clip(np.round((z.real - self.x0) / G), 0, self.w - 1), np.clip(np.round((z.imag - self.y0) / G), 0, self.h - 1)], 1).astype(int)

    def _far(self, z, closed):
        m, c = np.full((self.h, self.w), 255, np.uint8), self._cells(z)
        if closed:
            cv2.polylines(m, [c.astype(np.int32).reshape(-1, 1, 2)], True, 0, 1)
        m[c[:, 1], c[:, 0]] = 0
        return np.minimum(cv2.distanceTransform(m, cv2.DIST_L2, 5) * G / FINE, 250).astype(np.uint8).ravel()

    def point(self, s):
        s = np.asarray(s) % self.S / self.S * (len(self.line) - 1)
        i = np.minimum(s.astype(int), len(self.line) - 2)
        return self.line[i] * (1 - s + i) + self.line[i + 1] * (s - i)

    def lane(self, z):
        """place (complex) -> cm along the ring, cm left of the middle, number of the fine point"""
        a = np.clip((z.real - self.x0) / G + 0.5, 0, self.w - 1).astype(np.int64)
        b = np.clip((z.imag - self.y0) / G + 0.5, 0, self.h - 1).astype(np.int64)
        i = self.near[b * self.w + a]
        e = (z - self.mid[i]) * np.conj(self.head[i])
        return (i * self.step + np.clip(e.real, -2.0, 2.0)) % self.S, e.imag, i

    def hop(self, z, th, k, ahead=0.0):
        """The place from where the road so many cm ahead of the car looks the same, k dashes further on (k = array of whole numbers).
        ahead = 0: the same place beside the road. In a bend a wrong guess has turned itself so that the dashes ahead fit: there these must stay where they are in the picture"""
        s = (self.lane(z)[0] + ahead) % self.S
        s2 = np.interp(np.interp(s, self.cm, self.num) + k, self.num, self.cm) % self.S
        i, j = (np.round(q / self.step).astype(int) % self.m for q in (s, s2))
        t = self.head[j] / self.head[i]
        return self.point(s2) + (z - self.point(s)) * t, th + np.angle(t)


def spread(r):
    """how exactly a point on the floor r cm away is seen (cm), about"""
    return 0.32 + 0.010 * r + 0.0011 * r * r


LUT = {}


def table():
    if not LUT:
        d = np.arange(256) * FINE
        r = np.r_[3.0, (R_AT[:-1] + R_AT[1:]) / 2, 39.0]
        o = OUTLIER[:, None]
        T = np.log((1 - o) * np.exp(-0.5 * (d[None] / spread(r)[:, None]) ** 2) + o)
        for i, q in LITTLE.items():
            T[:, i] = q * np.log(OUTLIER)
        T = np.stack([T, T, T])                                                      # dash, line, middle line: [kind][distance class][cm]
        LUT["fit"] = T.astype(np.float32)
    return LUT["fit"], ln.every()


class Place:
    def __init__(self, ring, start=None, t=None, cmd=None, seed=1, n=None, hop=None, car=None, like=None):
        """like = (cm beside the middle, direction against the road) of the car, for start = None: nobody knows where it is, but how it stands in the lane is seen at once"""
        self.ring, self.n, self.rate, self.t, self.r = ring, n or N, hop or HOP, t, np.random.default_rng(seed)
        self.fit, (self.FX, self.FY) = table()
        self.car = ln.Car() if car is None else car                                  # its commands, delay and strength, and how the speed follows from them; lane.car may be shared
        self.cmd = self.car.cmd = self.car.cmd if cmd is None else cmd
        self.X = np.array([0, 0, 0, 0, 0, 1, 1, 0], float)
        self.C = np.diag([1e-5, 0.03 ** 2, 0.03 ** 2, 0.003 ** 2])                   # bend now, strengths, pull: the same for all guesses, one small Kalman filter
        self.at, self.off, self.sure, self.lost, self.quality, self.share, self.wide, self.way = 0.0, 0.0, 0.0, start is None, 0.7, 0.0, 9.0, 0.0
        self.bad, self.good, self.new, self.added, self.front, self.back, self.gone = 0.0, 0.0, [], 0, 0.0, 0.0, 0.0
        self.test, self.t_found = np.zeros(7), None                                  # since the place was found: cm driven, dashes that fit, dashes that do not, points of solid lines that fit, that do not, dashes of the known road that are seen, that are missing (each counted per cm driven)
        r = self.r
        if start is None:
            self.z, self.th = self._anywhere(N_ALL, like)
            self.found = False
        else:
            x, y, th, v, a, b, c, sure = start
            self.X[:] = x, y, th, v, 0.0, a, b, c
            k = self.n + N_HOP
            self.z = x + 1j * y + np.exp(1j * th) * r.normal(0, sure, k) + 1j * np.exp(1j * th) * r.normal(0, 0.5, k)
            self.th = th + r.normal(0, 0.05, k)
            self.found = True
            s, d, _ = ring.lane(np.array([x + 1j * y]))
            self.at, self.off = float(s[0]), float(d[0])
        self.W, self.twist = np.zeros(len(self.z)), r.normal(0, TWIST, len(self.z))

    def _anywhere(self, k, like=None):
        r, R = self.r, self.ring
        i = ((np.arange(k) + r.random(k)) * R.m / k).astype(int) % R.m
        d, a = r.uniform(-4.5, 4.5, k), r.normal(0, 0.25, k)
        if like is not None:
            sure = r.random(k) < 0.85
            d, a = np.where(sure, like[0] + r.normal(0, 0.8, k), d), np.where(sure, like[1] + r.normal(0, 0.08, k), a)
        return R.mid[i] + 1j * R.head[i] * d, np.angle(R.head[i]) + a

    def command(self, t, steer, gas):
        self.cmd.append((t, steer, gas))

    def move(self, t, turn, way):
        dt, X, r, k, bent = t - self.t, self.X, self.r, len(self.z), 0.0
        self.car.t = self.t
        gone, X[3] = self.car.drive(X[3], t, way)
        for d, bend, gas, side in self.car.plan(self.t, t):
            a = min(d / ln.LAG, 1.0)
            g = 1 if bend > 0 else 2
            bend, side = bend * ln.grip(X[3]), side * ln.grip(X[3])
            F = np.eye(4)
            F[0, 0], F[0, g], F[0, 3] = 1 - a, a * bend, a * side
            X[4] += (bend * X[4 + g] + side * X[7] - X[4]) * a
            self.C = F @ self.C @ F.T + np.diag(ln.NOISE[4:]) * d
            bent += X[4] * gone * d / dt
        q = math.sqrt(min(dt, 0.5))
        still = 0.15 if abs(X[3]) < 2.0 and abs(gone) < 0.15 else 1.0
        if turn is None:
            da = bent + r.normal(0, 0.12 * q * still + 0.12 * abs(bent), k)
        else:
            da = turn * (1 + self.twist) + r.normal(0, TURN_ERR[0] + TURN_ERR[1] * abs(turn), k) * (0.3 + 0.7 * still)
            if abs(turn - bent) > ODD:
                da[::3] = bent + r.normal(0, ODD_ERR, len(da[::3]))
        slide = r.normal(0, BLIND * q * still if way is None else math.hypot(SLIDE * q * still, UNSURE * getattr(way, "err", 0.0)), k)
        slide[::12] *= WIDER
        far = gone + slide + 1j * r.normal(0, ASIDE * q * still, k)
        self.z = self.z + far * np.exp(1j * (self.th + 0.5 * da))
        self.th = self.th + da
        e = math.exp(-dt / TWIST_S)
        self.twist = self.twist * e + r.normal(0, TWIST * math.sqrt(1 - e * e), k)
        self.t = self.car.t = t
        self.gone = way0 = gone
        if turn is not None and self.car.steers(way0, turn / way0 - X[4] if abs(way0) > 0.25 else 0.0, self.C[0, 0]):       # what the walls say about the bend now: strengths of the steering and pull
            s = (ln.TURN_ERR[0] + ln.TURN_ERR[1] * abs(turn)) / abs(way0) + 0.004
            H = self.C[0] / (self.C[0, 0] + s * s)
            X[4:8] += H * (turn / way0 - X[4])
            self.C = self.C - np.outer(H, self.C[0])
            X[5:8] = np.clip(X[5:8], *ln.STEERS)

    def points(self, dashes, lines):
        """what is seen: cm ahead of the camera, cm left, class of distance, kind, weight"""
        out = []
        D = np.asarray(dashes, float).reshape(-1, 5) if len(dashes) else np.zeros((0, 5))
        cut = D[:, 4] >= 1.0
        for kind, P, most, p in ((0, D[~cut], 14, POWER_D), (2, D[cut], 4, POWER_D / 2), (1, np.asarray(lines, float).reshape(-1, 2) if len(lines) else D[:0], 24, POWER_L)):
            if not len(P):
                continue
            u, v = np.clip(P[:, 0] + 0.5, 0, 639).astype(int), np.clip(P[:, 1] + 0.5, 0, 359).astype(int)
            x, y = self.FX[v, u], self.FY[v, u]
            r = np.hypot(x, y)
            ok = np.nonzero(r < 38.0)[0]
            ok = ok[np.argsort(r[ok])]
            if len(ok) > most:
                ok = ok[:most] if kind == 0 else ok[np.linspace(0, len(ok) - 1, most).astype(int)]
            r, x, y = r[ok], x[ok], y[ok]
            out.append(np.stack([x, y, np.searchsorted(R_AT, r), np.full(len(ok), kind), np.full(len(ok), p)], 1))
        Q = np.concatenate(out) if out else np.zeros((0, 5))
        if len(Q) and Q[:, 4].sum() > FULL:
            Q[:, 4] *= FULL / Q[:, 4].sum()
        return Q

    def score(self, z, th, Q):
        """log of how well the seen points lie on the ring: [guess][point]"""
        R, h = self.ring, np.exp(1j * th)
        c = (z + ln.AHEAD * h - (R.x0 + 1j * R.y0)) / G + (0.5 + 0.5j)
        h = h / G
        X, Y = Q[:, 0].astype(np.float32), Q[:, 1].astype(np.float32)
        hx, hy = h.real.astype(np.float32)[:, None], h.imag.astype(np.float32)[:, None]
        a, b = (hx * X - hy * Y + c.real.astype(np.float32)[:, None]).astype(np.int32), (hy * X + hx * Y + c.imag.astype(np.float32)[:, None]).astype(np.int32)
        np.clip(a, 0, R.w - 1, a)
        np.clip(b, 0, R.h - 1, b)
        k = Q[:, 3].astype(np.int32)
        b = b * R.w + a + k * (R.w * R.h)
        d = R.maps.ravel().take(b)
        self.cells = d                                                               # 253 and more: a cell that says little
        return self.fit.ravel().take(d + ((k * self.fit.shape[1] + Q[:, 2].astype(np.int32)) * 256))

    def see(self, t, dashes, lines=(), turn=None, way=None):
        Q = self.points(dashes, lines)
        dt = 0.0 if self.t is None else t - self.t
        self.t = t if self.t is None else self.t
        self.gone = 0.0
        if dt > 0:
            self.move(t, turn, way)
        if len(Q) >= 3:
            fresh = 0.15 + 0.85 * min(1.0, abs(self.gone) / 0.4)                          # a standing car shows the same picture again: little news
            fit = self.score(self.z, self.th, Q) @ (Q[:, 4] * fresh).astype(np.float32)
        else:
            fit = np.zeros(len(self.z))
        s, d, i = self.ring.lane(self.z)
        if self.found:                                                               # inside a group of guesses the picture counts fully, between the groups less
            R = self.ring
            u, u0 = np.interp(s, R.cm, R.num), float(np.interp((self.at + self.gone) % R.S, R.cm, R.num))
            g = np.round(u - u0).astype(int)
            g -= g.min()
            a = np.exp(self.W - self.W.max())
            f = fit - fit.max()
            both, alone = np.bincount(g, a * np.exp(f)), np.bincount(g, a)
            L = np.log(np.maximum(both, 1e-30) / np.maximum(alone, 1e-30))
            L -= L[alone > 1e-4 * alone.max()].max()
            fit = f + (np.minimum(BETA * L, L + (1 - BETA) * KNEE) - L)[g]
        self.W = self.W + fit
        a = ln.wrap(self.th - np.angle(self.ring.head[i]))
        self.W -= 0.3 * np.maximum(np.abs(d) - self.ring.room(d, i), 0.0) + 1.0 * np.maximum(np.abs(a) - 0.9, 0.0)
        self.W -= self.W.max()
        w = np.exp(self.W)
        w /= w.sum()
        self._answer(dt, w, s, d, Q, way)
        if self.ring.holes and self.sure > 0.9 and self.wide < 1.0:
            self._fill(Q)
        self._next(w)
        if self.found and self.quality < LOOK and len(Q) >= 4:
            self._around(Q)
        return self

    def _fill(self, Q):
        """Dashes seen in a hole of the ring: at the same place in four pictures, then the ring gets them"""
        R, X = self.ring, self.X
        q = Q[(Q[:, 3] == 0) & (Q[:, 2] < 4)]
        z = X[0] + 1j * X[1] + np.exp(1j * X[2]) * (ln.AHEAD + q[:, 0] + 1j * q[:, 1])
        c = R._cells(z)
        for p in z[R.maps[0][c[:, 1] * R.w + c[:, 0]] == HOLE]:
            j = min(range(len(self.new)), key=lambda i: abs(self.new[i][0] - p), default=None)
            if j is None or abs(self.new[j][0] - p) > 0.35 * R.gap:
                self.new.append([p, 1])
            else:
                n = self.new[j][1] + 1
                self.new[j] = [self.new[j][0] + (p - self.new[j][0]) / n, n]
                if n == 4:
                    R.add(self.new[j][0])
                    self.added += 1

    def _answer(self, dt, w, s, d, Q, way):
        """The strongest group of guesses (all within half a dash distance along the road), never the mean of two"""
        R = self.ring
        b = max(int(R.S / (R.gap / 5)), 40)
        h = np.bincount(np.minimum((s / R.S * b).astype(int), b - 1), w, b)
        h = sum(np.roll(h, q) for q in (-2, -1, 0, 1, 2))
        j = int(h.argmax())
        if self.found:                                                               # two groups equally good: stay with the one it had
            o = int(((self.at + self.gone) % R.S) / R.S * b)
            o = (o + np.arange(-2, 3)) % b
            o = int(o[h[o].argmax()])
            j = o if h[j] < 1.4 * h[o] else j
        c = (j + 0.5) / b * R.S
        e = ln.wrap((s - c) * (2 * math.pi / R.S)) * (R.S / (2 * math.pi))
        k = np.abs(e) < 0.55 * R.gap
        share = float(w[k].sum())
        n = np.round(e / R.gap).astype(int)                                          # the other groups near by
        o = [int(i) for i in range(-4, 5) if i and w[n == i].sum() > 0.08]
        self.front, self.back = max(o + [0]) * R.gap, -min(o + [0]) * R.gap
        q = w[k] / max(share, 1e-12)
        z, th0 = complex(q @ self.z[k]), float(self.th[k][0])
        th = th0 + float(q @ ln.wrap(self.th[k] - th0))
        X = self.X
        th = X[2] + ln.wrap(th - X[2])
        X[:3] = z.real, z.imag, th
        at, off, i = R.lane(np.array([z]))
        gone = GONE + float(R.room(off, i)[0]) - 7.0
        if way is None and self.found and dt > 0.01:                                 # the floor could not be read: then the dashes say whether the car is faster or slower
            X[3] = max(X[3] + max(-3.0, min(3.0, 0.15 * R.S / (2 * math.pi) * ln.wrap((float(at[0]) - self.at - self.gone) * 2 * math.pi / R.S) / dt)), 0.0)
        self.at, self.off, self.share = float(at[0]), float(off[0]), share
        self.wide = math.sqrt(float(q @ np.abs(self.z[k] - z) ** 2))
        if dt > 0:
            self.way += self.gone
        near = Q[:, 2] < 5 if len(Q) else np.zeros(0, bool)
        self.near = bool(near.sum() >= 4)
        if self.near:
            f = self.score(np.array([z]), np.array([th]), Q)[0][near] > -1.36
            self._test(f, Q, near, z, th)
            real, out = self.cells[0][near] < HOLE, int((self.cells[0][near] == OUTSIDE).sum())
            f = float((f & real).sum() / max(real.sum() + 0.1 * out, 0.5))               # what lies where the road has never been fits nothing: a place far outside must not look good
            f = min(f, 0.3) if abs(self.off) > gone else f
            self.quality += (f - self.quality) * min(1.0, dt / (0.2 if real.any() or abs(self.off) > gone else 0.6))
        self.sure = share * min(1.0, max(self.quality - 0.25, 0.0) / 0.4) * min(1.0, 2.5 / max(self.wide, 1e-3))
        if not self.found:
            self.good = self.good + dt if share > 0.9 and self.quality > 0.6 else 0.0
            self.found = self.good > 0.2
            self.lost = not self.found
            if self.found:
                self.t_found = self.t
        else:
            self.bad = min(self.bad + dt, 0.6) if self.quality < 0.42 else max(self.bad - 2 * dt, 0.0)
            self.lost = self.bad > 0.3 if not self.lost else self.bad > 0.05

    def _test(self, f, Q, near, z, th):
        """The place was found, but is it this road at all? What lies near the car in this picture, for and against it. A standing car sees nothing new"""
        if self.t_found is not None:
            c, cm, kind = self.cells[0][near], min(abs(self.gone), 3.0), Q[near, 3]
            q, P = (self.ring.q - z) * np.exp(-1j * th) - ln.AHEAD, Q[Q[:, 3] != 1]
            q = q[(q.real > 7.5) & (q.real < 17.0) & (np.abs(q.imag) < 0.5 * q.real)]      # these dashes of the known road must be in the picture
            seen = (np.abs(q[:, None] - P[:, 0] - 1j * P[:, 1]).min(1) < 1.5).sum() if len(q) and len(P) else 0
            dash, line = (kind == 0) & (c != HOLE) & (c != ONLINE), (kind == 1) & (c != OUTSIDE)
            self.test += cm, cm * (f & dash).sum(), cm * (~f & dash).sum(), cm * (f & line).sum(), cm * (~f & line).sum(), cm * seen, cm * (len(q) - seen)

    def bend(self, back, ahead):
        """How much does the direction of the road change between so many cm behind the car and so many ahead (rad)?"""
        i = np.arange(int((self.at - back) / self.ring.step), int((self.at + ahead) / self.ring.step) + 1, 2) % self.ring.m
        return float(np.ptp(np.unwrap(np.angle(self.ring.head[i]))))

    def _around(self, Q):
        """The guesses only move as the car drives and hop along the road. After a tight turn without a dash in the picture all of them can lie a few cm aside or look the wrong way, and none finds back.
        So when the pictures do not fit: guesses all around, and those that fit this picture best join with a small weight. The next pictures say whether the car is there"""
        X, r, k = self.X, self.r, N_LOOK
        z = X[0] + 1j * X[1] + np.exp(1j * X[2]) * (r.uniform(-REACH[0], REACH[0], k) + 1j * r.uniform(-REACH[1], REACH[1], k))
        th = X[2] + r.uniform(-REACH[2], REACH[2], k)
        fit = self.score(z, th, Q) @ Q[:, 4].astype(np.float32)
        _, d, i = self.ring.lane(z)
        fit = fit - 0.3 * np.maximum(np.abs(d) - self.ring.room(d, i), 0.0) - 1.0 * np.maximum(np.abs(ln.wrap(th - np.angle(self.ring.head[i]))) - 0.9, 0.0)
        c = np.cumsum(np.exp(fit - fit.max()))
        j = np.minimum(np.searchsorted(c, (np.arange(N_AROUND) + r.random()) / N_AROUND * c[-1]), k - 1)
        self.z, self.th = np.r_[self.z, z[j]], np.r_[self.th, th[j]]
        self.twist, self.W = np.r_[self.twist, r.normal(0, TWIST, N_AROUND)], np.r_[self.W, np.full(N_AROUND, math.log(AROUND * self.n / N_AROUND))]

    def _next(self, w):
        """Copy the good guesses, drop the bad ones; some copies hop to the neighbour dashes with a small weight"""
        n = self.n if self.found else max(self.n, 1500)
        k = n + N_HOP
        c = np.cumsum(w)
        i = np.minimum(np.searchsorted(c, (np.arange(n) + self.r.random()) / n * c[-1]), len(w) - 1)
        j = np.minimum(np.searchsorted(c, (np.arange(N_HOP) + self.r.random()) / N_HOP * c[-1]), len(w) - 1)
        z, th = self.ring.hop(self.z[j], self.th[j], self.r.permutation(np.resize([-1, 1, -1, 1, -2, 2, -1, 1, -3, 3], N_HOP)), self.r.uniform(0.0, HOP_VIEW, N_HOP))
        self.z, self.th, self.twist = np.r_[self.z[i], z], np.r_[self.th[i], th], np.r_[self.twist[i], self.twist[j]]
        self.W = np.r_[np.zeros(n), np.full(N_HOP, math.log(self.rate * n / N_HOP))]
