"""Where is the car on the board?  Written from zero, 25 Dec 2026.

Many guesses ("the car could stand here, pointing there, this fast") are moved with the commands that were sent. Every picture says which guesses
fit: the dashes and the solid lines it shows must lie on the dashes and lines of the stored map. Bad guesses die, good ones are copied.
When the picture does not fit well, a second search starts over the whole board; if it finds a place that fits clearly better, that one is taken.

    place = Place("maps/long.npz")
    place.command(t, steer_byte, gas_byte)            # every time a command is sent
    p = place.see(t, dashes, line_points)             # every picture: dashes = [(u, v, ...)] from eyes.dashes, line_points = [(u, v)] from seen.py
    p.s, p.side, p.angle, p.v, p.sure, p.lost         # cm along the lane, cm left of its middle, rad (+ = pointing left of the lane), cm/s, 0..1
    q = place.ahead(0.24)                             # the same for the moment when a command sent now begins to work
Board axes: x to the right, y up, cm. The place is that of the rear axle; p.at(cm) gives any point ahead of it. Same clock for t everywhere."""
import math
from collections import deque

import cv2
import numpy as np

# this car: steering table (1/cm, + = left) measured from above on 25 Dec, time from command to effect
WHEEL = np.array([0, 12, 31, 50, 67, 83, 100], float)
BEND = np.array([0.0545, 0.0400, 0.0190, -0.0020, -0.0250, -0.0470, -0.0760])
DELAY, LAG = 0.20, 0.06                                                             # together the 0.24-0.26 s that were measured
# the lens, same numbers as race/eyes/lane_eyes.py: zoom, bend, middle column and row, tilt up, roll (rad), height (cm); then where it sits on the car
LENS = [352.0, 0.56, 330.0, 180.0, 0.0244, -0.0209, 3.2]
AHEAD, LEFT, YAW = 3.0, 0.0, 0.0                                                    # cm ahead of the rear axle, cm to the left, rad
G, EDGE = 0.25, 30.0                                                                # map pictures: cm a cell, margin around the board
SIGMA = np.array([0.40, 0.6, 0.95, 1.6])                                            # how far off a seen point may lie, by distance ahead
SIG_AT = np.array([9.0, 14.0, 20.0])                                                # up to 9 cm the first, up to 14 cm the second ...
OUTLIER = 0.06
POWER, POWER_SEARCH = 0.26, 0.12                                                    # neighbouring points are not independent: do not count each one fully


def floor(u, v, q=LENS):
    """picture (column, row) -> cm ahead of the camera, cm to its left; nan above the floor"""
    f, w, cx, cy, p, roll, h = q
    du, dv = np.asarray(u, float) - cx, np.asarray(v, float) - cy
    c, s = math.cos(roll), math.sin(roll)
    du, dv = c * du + s * dv, -s * du + c * dv
    r = np.maximum(np.hypot(du, dv), 1e-6)
    a = np.arctan(w * r / f) / w
    rt, dn, z = np.sin(a) * du / r, np.sin(a) * dv / r, np.cos(a)
    down = dn * math.cos(p) - z * math.sin(p)
    k = np.where(down > 0.03, h / np.maximum(down, 0.03), np.nan)
    return (z * math.cos(p) + dn * math.sin(p)) * k, -rt * k


class Map:
    def __init__(self, path):
        z = np.load(path)
        self.mid, self.dash, self.size = z["mid"].astype(float), z["dash"].astype(float), z["size"].astype(float)
        self.left, self.right = z["left"].astype(float), z["right"].astype(float)
        self.n = len(self.mid)
        step = np.hypot(*(np.roll(self.mid, -1, 0) - self.mid).T)
        self.step, self.length = float(step.mean()), float(step.sum())
        t = np.roll(self.mid, -3, 0) - np.roll(self.mid, 3, 0)
        self.head = np.arctan2(t[:, 1], t[:, 0])
        self.normal = np.stack([-np.sin(self.head), np.cos(self.head)], 1)          # to the left
        turn = np.roll(self.head, -6) - np.roll(self.head, 6)
        self.bend = ((turn + np.pi) % (2 * np.pi) - np.pi) / (12 * self.step)       # 1/cm, + = left
        self.w, self.h = int((self.size[0] + 2 * EDGE) / G) + 1, int((self.size[1] + 2 * EDGE) / G) + 1
        lines = np.vstack([self._out(self.left, 0.4), self._out(self.right, -0.4)])  # the map has the inner edge, the picture gives the middle of the ink
        ink = np.vstack([q[:2] + np.linspace(-0.5, 0.5, 21)[:, None] * q[3] * np.array([math.cos(q[2]), math.sin(q[2])]) for q in self.dash])
        far = np.stack([self._far(self.dash[:, :2]), self._far(lines), self._far(ink)])
        fit = [np.log(np.exp(-0.5 * (far / s) ** 2) * (1 - OUTLIER) + OUTLIER) for s in SIGMA]
        self.fit = np.stack(fit, 1).astype(np.float32).reshape(-1)                   # [dash middle, line, dash ink][sigma][cell], 0 = perfect
        self.far = far.astype(np.float32).reshape(3, -1)
        self.w4, self.h4 = (self.w + 3) // 4, (self.h + 3) // 4                      # nearest point of the middle line, cells of 1 cm
        yy, xx = np.mgrid[0:self.h4, 0:self.w4] * 4 * G - EDGE
        P = np.stack([xx.ravel(), yy.ravel()], 1)
        self.idx = np.concatenate([((q[:, None] - self.mid[None]) ** 2).sum(2).argmin(1) for q in np.array_split(P, 60)])

    @staticmethod
    def _out(P, d):
        t = np.roll(P, -2, 0) - np.roll(P, 2, 0)
        t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
        return P + d * np.stack([-t[:, 1], t[:, 0]], 1)

    def _far(self, P):
        m = np.full((self.h, self.w), 255, np.uint8)
        c = np.round((P + EDGE) / G).astype(int)
        m[np.clip(c[:, 1], 0, self.h - 1), np.clip(c[:, 0], 0, self.w - 1)] = 0
        return cv2.distanceTransform(m, cv2.DIST_L2, 5).astype(np.float32) * G

    def lane(self, x, y, th):
        """along (cm), beside the middle (cm, + = left), angle to the lane (rad)"""
        x, y, th = np.asarray(x, float), np.asarray(y, float), np.asarray(th, float)
        cx = np.clip((x + EDGE) / (4 * G) + 0.5, 0, self.w4 - 1).astype(np.int64)
        cy = np.clip((y + EDGE) / (4 * G) + 0.5, 0, self.h4 - 1).astype(np.int64)
        i = self.idx[cy * self.w4 + cx]
        dx, dy, nx, ny = x - self.mid[i, 0], y - self.mid[i, 1], self.normal[i, 0], self.normal[i, 1]
        s = (i * self.step + np.clip(dx * ny - dy * nx, -2, 2)) % self.length
        return s, dx * nx + dy * ny, (th - self.head[i] + np.pi) % (2 * np.pi) - np.pi


class Spot:
    """One answer."""

    def __init__(self, m, t, x, y, th, v, sure, lost, fit, spread):
        self.map, self.t, self.x, self.y, self.th, self.v, self.sure, self.lost, self.fit, self.spread = m, t, x, y, th, v, sure, lost, fit, spread
        s, d, a = m.lane(x, y, th)
        self.s, self.side, self.angle = float(s), float(d), float(a)

    def at(self, cm):
        """A point cm ahead of the rear axle: x, y, along, beside"""
        x, y = self.x + cm * math.cos(self.th), self.y + cm * math.sin(self.th)
        s, d, _ = self.map.lane(x, y, self.th)
        return x, y, float(s), float(d)


class Search:
    """One cloud of guesses: x, y, direction, speed, bend now, strength of left steering, of right steering, trim."""
    FIRST, FEW = 3500, 1200

    def __init__(self, m, n, rng, t, start=None):
        self.map, self.n, self.rng, self.t, self.t0 = m, n, rng, t, t
        self.P = self._anywhere(self.FIRST) if start is None else self._near(start, self.FIRST)
        self.W = np.zeros(self.FIRST)
        self.found, self.lost, self.quality, self.sure, self.spot, self.way, self.good, self.bad = False, True, 0.5, 0.0, None, 0.0, 0.0, 0.0
        self.kappa, self.gains, self.across, self.tilt = 0.0, (1.0, 1.0, 0.0), 9.0, 9.0          # across, tilt: how sure it is beside (cm) and in angle (rad)
        if start is not None:                                                       # the start arrow: the place is known
            self.found, self.lost = True, False

    def _anywhere(self, n):
        r = self.rng
        i = ((np.arange(n) + r.random(n)) * self.map.n / n).astype(int) % self.map.n
        d, a = r.uniform(-4.5, 4.5, n), r.normal(0, 0.28, n)
        q = self.map.mid[i] + d[:, None] * self.map.normal[i]
        P = np.zeros((8, n))
        P[0], P[1], P[2], P[3] = q[:, 0], q[:, 1], self.map.head[i] + a, r.uniform(0, 30, n)
        P[5], P[6], P[7] = r.normal(1, 0.07, n), r.normal(1, 0.07, n), r.normal(0, 0.002, n)
        return P

    def _near(self, s0, n):
        """The car stands at the start arrow: s0 cm along the lane, put there by hand"""
        r, m = self.rng, self.map
        i = np.round((s0 + r.normal(0, 8.0, n)) / m.step).astype(int) % m.n
        d = r.normal(0, 2.0, n)
        q = m.mid[i] + d[:, None] * m.normal[i]
        P = np.zeros((8, n))
        P[0], P[1], P[2] = q[:, 0], q[:, 1], m.head[i] + r.normal(0, 0.15, n)
        P[5], P[6], P[7] = r.normal(1, 0.05, n), r.normal(1, 0.05, n), r.normal(0, 0.0015, n)
        return P

    def move(self, plan, dt):
        P, r, n = self.P, self.rng, self.P.shape[1]
        for d_t, bend, gas in plan:
            want = bend * (P[5] if bend > 0 else P[6]) + P[7]
            P[4] += (want - P[4]) * min(d_t / LAG, 1.0)
            if gas <= 0x80:
                P[3] *= math.exp(-d_t / 0.25)
            d = P[3] * d_t
            th = P[2] + 0.5 * P[4] * d
            P[0] += d * np.cos(th)
            P[1] += d * np.sin(th)
            P[2] += P[4] * d
        q = math.sqrt(max(min(dt, 0.5), 1e-4))
        N = r.standard_normal((7, n))
        P[3] += N[0] * (24 * q)
        np.clip(P[3], 0, 75, P[3])
        P[0] += N[1] * (0.8 * q)
        P[1] += N[2] * (0.8 * q)
        P[2] += N[3] * (0.16 * q)
        P[5:7] += N[4:6] * (0.06 * q)
        np.clip(P[5:7], 0.6, 1.4, P[5:7])
        P[7] = np.clip(P[7] + N[6] * (0.003 * q), -0.012, 0.012)

    def score(self, x, y, th, Q):
        """How well the seen points Q lie on the map, for many places at once: [place][point], 0 = perfect"""
        m = self.map
        c, s = np.cos(th), np.sin(th)
        cx, cy = x + AHEAD * c - LEFT * s, y + AHEAD * s + LEFT * c
        c, s = np.cos(th + YAW)[:, None].astype(np.float32), np.sin(th + YAW)[:, None].astype(np.float32)
        X, Y, g = Q[:, 0], Q[:, 1], np.float32(1 / G)
        a = (((cx + EDGE) / G + 0.5)[:, None].astype(np.float32) + g * (c * X - s * Y)).astype(np.int64)
        b = (((cy + EDGE) / G + 0.5)[:, None].astype(np.float32) + g * (s * X + c * Y)).astype(np.int64)
        np.clip(a, 0, m.w - 1, a)
        np.clip(b, 0, m.h - 1, b)
        b *= m.w
        b += a
        b += Q[:, 3].astype(np.int64)
        return m.fit.take(b)

    def step(self, t, plan, Q):
        dt = t - self.t
        if dt > 0:
            self.move(plan, dt)
        self.t = t
        moved = self.spot.v * dt if self.spot else 0.0
        self.way += moved
        if len(Q) >= 4:
            P = self.P
            if not self.found and self.spot is not None:                            # still looking: a few fresh guesses that fit this very picture
                new = self._anywhere(900)
                top = np.argsort(-self.score(new[0], new[1], new[2], Q).sum(1))[:40]
                new[3, top] = np.clip(self.spot.v + self.rng.normal(0, 6, 40), 0, 60)
                bad = np.argpartition(self.W, 40)[:40]
                P[:, bad], self.W[bad] = new[:, top], np.median(self.W) - 1.0
            fresh = 1.0 if self.spot is None else 0.15 + 0.85 * min(1.0, moved / 0.4)     # a standing car shows the same picture again: little news
            self.W += self.score(P[0], P[1], P[2], Q).sum(1) * ((POWER if self.found else POWER_SEARCH) * fresh * min(1.0, 16.0 / len(Q)))
        s, d, a = self.map.lane(self.P[0], self.P[1], self.P[2])
        self.W -= 0.02 * np.maximum(np.abs(d) - 8.0, 0.0) + 0.05 * np.maximum(np.abs(a) - 1.2, 0.0)      # far outside or across the lane: not likely
        self.W -= self.W.max()
        w = np.exp(self.W)
        w /= w.sum()
        self._answer(t, dt, w, s, Q)
        k = np.abs((s - self.spot.s + self.map.length / 2) % self.map.length - self.map.length / 2) < 14.0
        if k.any():
            q, d, a = w[k] / w[k].sum(), d[k], a[k]
            self.across, self.tilt = math.sqrt(float(q @ (d - q @ d) ** 2)), math.sqrt(float(q @ (a - q @ a) ** 2))
        if 1.0 / float(w @ w) < 0.5 * len(w):                                       # copy the good guesses, drop the bad ones
            k = self.n if self.found else self.FEW
            c = np.cumsum(w)
            i = np.minimum(np.searchsorted(c, (np.arange(k) + self.rng.random()) / k * c[-1]), len(w) - 1)
            self.P, self.W = self.P[:, i], np.zeros(k)

    def _answer(self, t, dt, w, s, Q):
        m, P = self.map, self.P
        nb = max(8, int(m.length / 8))
        h = np.bincount(np.minimum((s / m.length * nb).astype(int), nb - 1), w, nb)
        c = (int((h + np.roll(h, 1) + np.roll(h, -1)).argmax()) + 0.5) / nb * m.length
        ww = w * (np.abs((s - c + m.length / 2) % m.length - m.length / 2) < 12.0)
        share = float(ww.sum())
        ww = ww / share
        x, y, v, self.kappa, g1, g2, g3 = (float(q) for q in P[[0, 1, 3, 4, 5, 6, 7]] @ ww)
        self.gains = (g1, g2, g3)
        th = math.atan2(float(ww @ np.sin(P[2])), float(ww @ np.cos(P[2])))
        spread = math.sqrt(float(ww @ ((P[0] - x) ** 2 + (P[1] - y) ** 2)))
        fit = float("nan")
        near = Q[:, 2] < 20
        if near.sum() >= 4:
            fit = float((self.score(np.array([x]), np.array([y]), np.array([th]), Q)[0][near] > -1.2).mean())
            self.quality += (fit - self.quality) * min(1.0, dt / 0.25)
        self.sure = share * min(1.0, max(self.quality - 0.2, 0.0) / 0.45) * min(1.0, 3.0 / max(spread, 1e-3))
        if not self.found:
            self.good = self.good + dt if share > 0.93 and spread < 2.6 and self.quality > 0.66 else 0.0
            self.found = self.good > 0.30 and self.way > 7.0
            self.lost = not self.found
        else:
            self.bad = min(self.bad + dt, 0.6) if self.quality < 0.42 or spread > 7.0 else max(self.bad - 2 * dt, 0.0)
            self.lost = self.bad > 0.3 if not self.lost else self.bad > 0.05
        self.spot = Spot(m, t, x, y, th, v, 0.3 * self.sure if self.lost else self.sure, self.lost, fit, spread)


class Place:
    def __init__(self, map_file, n=300, seed=1, delay=DELAY, bend=BEND, lens=LENS):
        self.map = map_file if isinstance(map_file, Map) else Map(map_file)
        v, u = np.mgrid[0:360, 0:640]
        self.X, self.Y = (q.astype(np.float32) for q in floor(u, v, lens))
        self.n, self.seed, self.delay, self.table = n, seed, delay, np.asarray(bend, float)
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self.t, self.cmd, self.main, self.rival = None, deque([(-1e9, 0x80, 0x80)], 400), None, None
        self.better, self.rest, self.jumps = 0.0, 0.0, 0

    def stand(self, t, s0):
        """Forget everything: the car stands at the start arrow, s0 cm along the lane."""
        self.t, self.rival, self.better = t, None, 0.0
        self.main = Search(self.map, self.n, self.rng, t, s0)

    def best(self, Q, s0, near=True):
        """The place that fits this one picture best: near the start arrow (s0 cm along the lane), or anywhere else on the board -> (score, share that fits)"""
        S = Search(self.map, self.n, self.rng, 0.0, s0 if near else None)
        P = S.P[:3]
        if not near:
            away = np.abs((self.map.lane(*P)[0] - s0 + self.map.length / 2) % self.map.length - self.map.length / 2) > 22.0
            P = P[:, away]
        v = S.score(P[0], P[1], P[2], Q).sum(1)
        for w in (0.8, 0.3):                                                        # look closer around the best ones
            top = np.argpartition(-v, 40)[:40]
            N = self.rng.normal(0, 1, (3, 800)) * np.array([[w], [w], [0.06 * w]])
            P = np.concatenate([P[:, top], np.repeat(P[:, top], 20, 1) + N], 1)
            v = S.score(P[0], P[1], P[2], Q).sum(1)
        i = int(v.argmax())
        return float(v[i]), float((S.score(P[0, i:i + 1], P[1, i:i + 1], P[2, i:i + 1], Q)[0] > -1.2).mean())

    def command(self, t, steer_byte, gas_byte):
        self.cmd.append((t, steer_byte, gas_byte))

    def _plan(self, a, b):
        """The commanded bend (1/cm) and throttle that work between a and b, in pieces of about 20 ms: [(dt, bend, gas)]"""
        k = max(1, int(math.ceil((b - a) / 0.02 - 1e-6)))
        dt, out, j = (b - a) / k, [], len(self.cmd) - 1
        for q in range(k - 1, -1, -1):                                              # from the newest back
            t = a + (q + 0.5) * dt - self.delay
            while j > 0 and self.cmd[j][0] > t:
                j -= 1
            out.append((dt, float(np.interp((self.cmd[j][1] - 64) / 1.28, WHEEL, self.table)), self.cmd[j][2]))
        return out[::-1]

    def points(self, dashes, lines, cm=False):
        """[(cm ahead of the camera, cm left, distance, row of the fit table)]; cm=True: they are cm already (from lane_eyes: points ON the dashes)"""
        out, size = [], self.map.w * self.map.h
        for kind, S, most in ((2 if cm else 0, dashes, 12), (1, lines, 18)):
            if S is None or len(S) == 0:
                continue
            S = S[:, :2] if isinstance(S, np.ndarray) else np.array([q[:2] for q in S], np.float32)
            if cm:
                x, y = S[:, 0], S[:, 1]
            else:
                u, v = np.clip(S[:, 0] + 0.5, 0, 639).astype(int), np.clip(S[:, 1] + 0.5, 0, 359).astype(int)
                x, y = self.X[v, u], self.Y[v, u]
            r = np.hypot(x, y)
            ok = np.nonzero(r < 30)[0]
            ok = ok[np.argsort(r[ok])]
            if len(ok) > most:
                ok = ok[:most] if kind == 0 else ok[np.linspace(0, len(ok) - 1, most).astype(int)]
            out.append(np.stack([x[ok], y[ok], r[ok], (kind * len(SIGMA) + np.searchsorted(SIG_AT, r[ok])) * size], 1))
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 4), np.float32)

    def see(self, t, dashes, lines=(), cm=False):
        Q = self.points(dashes, lines, cm)
        if self.main is None:
            self.t, self.main = t, Search(self.map, self.n, self.rng, t)
        dt = t - self.t
        plan = self._plan(self.t, t) if dt > 0 else []
        self.t = t
        a = self.main
        a.step(t, plan, Q)
        self.rest = max(self.rest - dt, 0.0)
        if a.found and self.rival is None and self.rest <= 0 and len(Q) >= 8 and (a.quality < 0.70 or a.lost):
            self.rival, self.better = Search(self.map, self.n, self.rng, t), 0.0     # a second opinion, from all over the board
        elif self.rival is not None:
            b = self.rival
            b.step(t, plan, Q)
            apart = math.hypot(a.spot.x - b.spot.x, a.spot.y - b.spot.y) > 6 or abs((a.spot.th - b.spot.th + math.pi) % (2 * math.pi) - math.pi) > 0.6
            if b.found and not apart:
                if a.lost:
                    self.main = b
                self.rival, self.rest = None, 0.5
            elif b.found:
                self.better = self.better + dt if b.quality > a.quality + (0.0 if a.lost else 0.10) else 0.0
                if self.better > (0.1 if a.lost else 0.35):
                    self.main, self.rival, self.rest = b, None, 0.5
                    self.jumps += 1
            if self.rival is not None and (t - b.t0 > 6.0 or (a.quality > 0.85 and not a.lost)):
                self.rival, self.rest = None, 0.5
        return self.main.spot

    @property
    def spot(self):
        return self.main.spot

    def ahead(self, seconds):
        """The place `seconds` later, driven with the commands already sent (they are still on their way)."""
        a, p = self.main, self.main.spot
        x, y, th, k, v = p.x, p.y, p.th, a.kappa, p.v
        for dt, bend, _ in self._plan(self.t, self.t + seconds):
            want = bend * (a.gains[0] if bend > 0 else a.gains[1]) + a.gains[2]
            k += (want - k) * min(dt / LAG, 1.0)
            d = v * dt
            x += d * math.cos(th + 0.5 * k * d)
            y += d * math.sin(th + 0.5 * k * d)
            th += k * d
        return Spot(self.map, self.t + seconds, x, y, th, v, p.sure, p.lost, p.fit, p.spread)
