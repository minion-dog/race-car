"""The road, learned only from the car's own camera while it drives. Nothing about any board is stored in advance.  Written from zero, 25 Dec 2026.

The dashes are the landmarks. Every picture shows some of them. Those the car already knows tell it how it moved; new ones further along are added to the
chain of dashes. So the car always knows the road behind it and as far ahead as it has seen, also when the line leaves the picture for a moment.
When it comes round to the dashes it knows from the first lap, the chain is closed to a ring: from then on it knows the whole track.

    lane = Lane()
    lane.command(t, steer_byte, gas_byte)       every command that is sent
    lane.see(t, dashes, lines, walls, chain)    every picture: dashes [(u, v, scale, length, ink)], lines [(u, v)], walls mask, chain = first dashes of eyes.middle_line
    lane.X                                      x, y, direction of the rear axle, speed, bend ...  (cm, rad; axes of the car's own map)
    lane.path(back, ahead)                      the middle line around the car: x, y, direction, bend (+ = left), how much of it was really seen"""
import math
from collections import deque

import numpy as np

# this car: steering table (1/cm, + = left), time from command to effect; the lens and where it sits on the car
WHEEL = np.array([-50, 0, 12, 31, 50, 67, 83, 100, 149], float)                    # 0..100 = steering byte 0x40..0xC0; the ends are the bytes 0x00 and 0xFF
BEND = np.array([0.0650, 0.0575, 0.0420, 0.0200, -0.0020, -0.0260, -0.0490, -0.0760, -0.0810])
DELAY, LAG = 0.20, 0.06
GAS, SPEED = np.array([0x88, 0x89, 0x90, 0x92, 0x95, 0x98, 0x9C, 0xA4, 0xB4], float), np.array([0, 2.0, 15.5, 18.0, 23.5, 26.0, 30.0, 40.0, 60.0])       # cm/s, straight ahead
LENS = [290.0, 0.50, 322.0, 180.0, 0.0210, -0.0170, 3.75]                           # zoom, bend, middle column and row, tilt up, roll (rad), height (cm)
AHEAD = 3.0                                                                         # the lens is this far ahead of the rear axle (cm)
NOISE = np.array([0.8, 0.8, 0.10, 24.0, 0.01, 0.05, 0.05, 0.003]) ** 2              # what the movement model does not know, per second
TURN_ERR = (0.008, 0.06)                                                            # the turning read from the walls: rad a picture, and share of it
PITCH_ERR = 0.006                                                                   # the car nods: one error for all distances in a picture (rad)
KEEP = 0.85
WIDE_STEP, WIDE_N = 3.0, 1024                                                       # the width of the road is kept for every 3 cm of it
SEE_NEW, SEE_OLD = 32.0, 36.0                                                       # new dashes up to this far away, known ones up to this far (cm)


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


def picture(x, y, q=LENS):
    """The other way round: cm ahead of the camera, cm left -> column, row"""
    f, w, cx, cy, p, roll, h = q
    x, y = np.asarray(x, float), np.asarray(y, float)
    z, dn, rt = x * math.cos(p) - h * math.sin(p), x * math.sin(p) + h * math.cos(p), -y
    flat = np.maximum(np.hypot(rt, dn), 1e-9)
    r = np.tan(np.minimum(np.arctan2(flat, z) * w, 1.5)) * f / w
    du, dv = r * rt / flat, r * dn / flat
    c, s = math.cos(roll), math.sin(roll)
    return cx + c * du - s * dv, cy + s * du + c * dv


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Car:
    """x, y, direction, speed, bend now, strength of left steering, of right steering, trim - and how sure all that is (Kalman filter)."""

    def __init__(self, delay=DELAY, table=BEND):
        self.delay, self.table = delay, np.asarray(table, float)
        self.cmd = deque([(-1e9, 0x80, 0x80)], 400)
        self.reset()

    def reset(self):
        self.t, self.power, self.roll = None, 1.0, 0.0                               # power = how fast the car is just now compared with the table (battery, floor)
        self.X = np.array([0, 0, 0, 0, 0, 1, 1, 0], float)
        self.P = np.diag([1e-6, 1e-6, 1e-6, 1.0, 1e-5, 0.08 ** 2, 0.08 ** 2, 0.002 ** 2])

    def plan(self, a, b):
        """The bend (1/cm) and throttle that work between a and b, in pieces of about 20 ms: [(dt, bend, gas)]"""
        k = max(1, int(math.ceil((b - a) / 0.02 - 1e-6)))
        dt, out, j = (b - a) / k, [], len(self.cmd) - 1
        for q in range(k - 1, -1, -1):
            t = a + (q + 0.5) * dt - self.delay
            while j > 0 and self.cmd[j][0] > t:
                j -= 1
            out.append((dt, float(np.interp((self.cmd[j][1] - 64) / 1.28, WHEEL, self.table)), self.cmd[j][2]))
        return out[::-1]

    def push(self, v, bend, gas, dt):
        """The speed after dt, and how much of the old one is still in it"""
        full = min(abs(bend) / 0.07, 1.0)
        goal = 0.0 if gas <= 0x88 else self.power * float(np.interp(gas, GAS, SPEED)) * (1 - (1 - float(np.interp(gas, [0x90, 0x95], [0.75, 1.0]))) * full * full)
        e = math.exp(-dt / (0.45 if goal > v else 0.28))
        return goal + (v - goal) * e, e

    def learn_power(self, dv):
        """The pictures say the car is dv faster than it should be with these commands"""
        gas = self.plan(self.t - 0.02, self.t)[0][2]
        self.roll = self.roll + 0.034 if gas > 0x88 else 0.0
        if self.roll > 0.8 and self.X[3] > 6.0:
            self.power = min(1.5, max(0.6, self.power * (1 + 0.12 * max(-3.0, min(3.0, dv)) / max(self.X[3], 12.0))))

    def move(self, t, turn=None):
        """On to time t. turn = how far the walls say the car turned since the last picture (rad), or None"""
        if self.t is None:
            self.t = t
        if t <= self.t:
            return
        X, P = self.X, self.P
        whole, way = t - self.t, 0.0
        for dt, bend, gas in self.plan(self.t, t):
            a = min(dt / LAG, 1.0)
            g = 5 if bend > 0 else 6
            k = X[4] + (bend * X[g] + X[7] - X[4]) * a
            d = X[3] * dt
            da = k * d if turn is None else turn * dt / whole
            m = X[2] + 0.5 * da
            c, s = math.cos(m), math.sin(m)
            F = np.eye(8)
            F[4, 4], F[4, g], F[4, 7] = 1 - a, a * bend, a
            F[0, 2], F[1, 2] = -d * s, d * c
            if turn is None:
                hk = 0.5 * d * d
                F[0, 3], F[1, 3], F[2, 3] = dt * c - 0.5 * k * d * dt * s, dt * s + 0.5 * k * d * dt * c, k * dt
                for j in (4, g, 7):
                    F[0, j], F[1, j], F[2, j] = -hk * s * F[4, j], hk * c * F[4, j], d * F[4, j]
            else:
                F[0, 3], F[1, 3] = dt * c, dt * s
            v, F[3, 3] = self.push(X[3], bend, gas, dt)
            X[0] += d * c
            X[1] += d * s
            X[2] += da
            way += d
            X[3] = v
            X[4] = k
            still = 0.15 if X[3] < 2.0 else 1.0                                      # a standing car does not turn or slip
            P = F @ P @ F.T
            N = NOISE * dt * np.array([still, still, still, 1, 1, 1, 1, 1])
            if turn is not None:
                N[2] = (TURN_ERR[0] ** 2 + (TURN_ERR[1] * turn) ** 2) * dt / whole
            P[range(8), range(8)] += N
        X[3] = min(max(X[3], 0.0), 90.0)
        X[5:7] = np.clip(X[5:7], 0.6, 1.5)
        X[7] = min(max(X[7], -0.012), 0.012)
        self.P, self.t = 0.5 * (P + P.T), t
        if turn is not None and way > 0.25:                                          # the walls also say how much the car bends now
            H = np.zeros((1, 8))
            H[0, 4] = 1.0
            r = (TURN_ERR[0] + TURN_ERR[1] * abs(turn)) / way + 0.004
            self.correct(H, np.array([turn / way - X[4]]), np.array([[r * r]]))

    def world(self, x, y):
        """points in cm ahead of the camera / left -> map"""
        c, s = math.cos(self.X[2]), math.sin(self.X[2])
        return self.X[0] + c * (x + AHEAD) - s * y, self.X[1] + s * (x + AHEAD) + c * y

    def correct(self, H, r, R, gate=None):
        S = H @ self.P @ H.T + R
        K = np.linalg.solve(S, H @ self.P).T
        self.X += K @ r
        self.P = self.P - K @ S @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        self.X[3] = max(self.X[3], 0.0)
        self.X[5:7] = np.clip(self.X[5:7], 0.6, 1.5)


def spread(x, y):
    """How exactly a dash is seen: along the line of sight, across it (cm), and the direction of sight"""
    r = np.hypot(x, y)
    return 0.30 + 0.0022 * r * r, 0.22 + 0.018 * r, np.arctan2(y, x), r


class Lane:
    def __init__(self, delay=DELAY, table=BEND):
        self.car = Car(delay, table)
        v, u = np.mgrid[0:360, 0:640]
        self.FX, self.FY = (q.astype(np.float32) for q in floor(u, v))
        self.reset()

    def reset(self):
        self.car.reset()
        self.p = np.zeros((0, 2))                                                   # the dashes in order: place, information (2x2), times seen, cm along the road
        self.L = np.zeros((0, 2, 2))
        self.n, self.s = np.zeros(0, int), np.zeros(0)
        self.hit = np.zeros(0)                                                      # share of the pictures from near in which the dash was really there
        self.sure = np.zeros(0, int)                                                # pictures from near with the dash
        self.miss = np.zeros(0, int)                                                # pictures in a row that should show the dash and do not
        self.gap = 6.0                                                              # usual distance from dash to dash (cm)
        self.quality, self.seen, self.t_seen, self.at, self.way = 0.0, 0, -9.0, 0.0, 0.0
        self.edge = [[], []]                                                        # (cm along, cm beside) of the solid lines left and right
        self.half = [None, None]                                                    # usual distance to them
        self.wide = np.zeros((2, WIDE_N, 2))                                        # distance to them place by place: value, how sure
        self.ring = None
        self.t_near, self.lost, self.looked, self.bad, self.track, self.laps_at = None, 0, 0, 0.0, None, None

    def fresh(self):
        """Forget the chain, not the closed track and not the way driven"""
        self.p, self.L, self.n, self.s = np.zeros((0, 2)), np.zeros((0, 2, 2)), np.zeros(0, int), np.zeros(0)
        self.hit, self.sure, self.miss, self.ring, self.looked, self.bad, self.at = np.zeros(0), np.zeros(0, int), np.zeros(0, int), None, 0, 0.0, 0.0
        self.wide[:] = 0.0

    @property
    def X(self):
        return self.car.X

    def command(self, t, steer, gas):
        self.car.cmd.append((t, steer, gas))

    # ---- one picture
    def on_floor(self, q):
        u, v = np.clip(q[:, 0] + 0.5, 0, 639).astype(int), np.clip(q[:, 1] + 0.5, 0, 359).astype(int)
        return self.FX[v, u].astype(float), self.FY[v, u].astype(float)

    def see(self, t, dashes, lines, walls, chain=None, turn=None):
        self.car.move(t, turn)
        D = np.asarray(dashes, float).reshape(-1, 5) if len(dashes) else np.zeros((0, 5))
        x, y = self.on_floor(D) if len(D) else (np.zeros(0), np.zeros(0))
        ok = np.hypot(x, y) < 48.0
        D, x, y = D[ok], x[ok], y[ok]
        if len(self.p) < 3:
            self.begin(D, x, y, chain, t)
            return
        whole = D[:, 4] < 1.0                                                        # the others are cut off by the edge of the picture: they only say where the road is
        cx, cy = x[~whole], y[~whole]
        D, x, y = D[whole], x[whole], y[whole]
        far, side, look, r = spread(x, y)
        v = self.X[3]
        mine = self.match(D, x, y, far, side, look, r)
        if (mine >= 0).any():
            self.car.learn_power(self.X[3] - v)
        self.drop(D, x, y, mine, cx, cy)
        if len(self.p) < 3:
            self.begin(D, x, y, chain, t)
            return
        self.fix_side(cx, cy, 0.0, 0.7, 1.8)
        if self.ring is None and self.t_near is not None and t - self.t_near > 0.12 and (mine[r < 20] < 0).sum() >= 2:
            self.again(D, x, y, chain, t)
            mine = self.match(D, x, y, far, side, look, r)
        if self.ring is not None:
            self.check(t, r, mine, chain)
            if self.ring is None:
                return
        if (mine[r < 20] >= 0).any() or self.t_near is None:
            self.t_near = t
        self.use_lines(lines, self.t_near == t)
        self.learn(D, x, y, far, side, look, r, mine, walls)
        self.where()
        near = r < 20
        good = float((mine[near] >= 0).mean()) if near.sum() >= 2 else None
        if good is not None:
            self.quality += (good - self.quality) * 0.2
        self.seen = int((mine >= 0).sum())
        if self.seen:
            self.t_seen = t
        if self.ring is None and len(self.p) >= 12 and self.sure[-1] + self.n[-1] and len(self.p) != self.looked:
            self.looked = len(self.p)
            if self.track is not None:
                self.find()
            if self.ring is None:
                self.close()

    def choose(self, chain, way):
        """Of the chains of dashes that the eyes offer (list of pixel arrays): the one that leads most the way the road goes"""
        if callable(chain):
            chain = chain()
        best = None
        for q in chain or []:
            q = np.asarray(q, float)
            if len(q) < 2:
                continue
            x, y = self.on_floor(q)
            k = min(2, len(q) - 1)
            a = abs(wrap(math.atan2(y[k] - y[0], x[k] - x[0]) - way)) + 0.03 * abs(math.hypot(x[0], y[0]) - 8.0) - 0.05 * min(len(q), 5)
            if best is None or a < best[0]:
                best = (a, q)
        return None if best is None else best[1]

    def again(self, D, x, y, chain, t):
        """The end of the chain is lost: the dashes that are near and well seen now carry it on. How far the car came since is known from its own movement."""
        q = self.choose(chain, wrap(self.end_way() - self.X[2]))
        if q is None:
            return
        x, y = self.on_floor(q)
        far, side, look, r = spread(x, y)
        if r[0] > 20:
            return
        if t - self.t_near > 1.0:                                                    # too long without the road (or a hand moved the car): begin afresh
            self.fresh()
            self.begin(D, x, y, [q], t)
            return
        W = np.stack(self.car.world(x, y), 1)
        while len(self.p) > 3 and self.sure[-1] < 3 and self.to_car(self.p[-1])[0] > -2.0:         # what was only seen from far and was not there from near
            self.cut(len(self.p) - 1)
        G = W[0] - self.p[-1]
        d = float(np.hypot(*G))
        if d < 0.6 * self.gap or self.to_car(self.p[-1])[0] > x[0] + AHEAD:          # it is no new piece
            return
        s = self.s[-1] + max(d, self.gap) * (1.0 + min(d, 60.0) / 400.0)
        I = self.info(far, side, look)
        for i in range(len(W)):
            if i:
                s += float(np.hypot(*(W[i] - W[i - 1])))
            self.add(len(self.p), W[i], I[i], s)
        self.lost += 1

    def begin(self, D, x, y, chain, t):
        """The first dashes: the chain that eyes.middle_line found (at least 3)"""
        q = self.choose(chain, 0.0)
        if q is None:
            return
        x, y = self.on_floor(q)
        far, side, look, r = spread(x, y)
        wx, wy = self.car.world(x, y)
        p = np.stack([wx, wy], 1)
        d = np.hypot(*np.diff(p, axis=0).T)
        self.gap = float(np.clip(np.median(d), 2.0, 11.0))
        s0 = r[0] + AHEAD
        self.p, self.s = p, s0 + np.concatenate([[0], np.cumsum(d)])
        self.L, self.n, self.hit, self.sure = self.info(far, side, look), np.ones(len(p), int), np.full(len(p), 0.6), np.zeros(len(p), int)
        self.miss = np.zeros(len(p), int)
        self.quality, self.seen, self.t_seen = 1.0, len(p), t
        self.where()

    def info(self, far, side, look, share=0.35):
        """How much a sight of a dash tells about its place (2x2 for each), in map axes"""
        a = look + self.X[2]
        c, s = np.cos(a), np.sin(a)
        i1, i2 = share / far ** 2, share / side ** 2
        M = np.empty((len(far), 2, 2))
        M[:, 0, 0], M[:, 1, 1] = c * c * i1 + s * s * i2, s * s * i1 + c * c * i2
        M[:, 0, 1] = M[:, 1, 0] = c * s * (i1 - i2)
        return M

    def match(self, D, x, y, far, side, look, r):
        """Which seen dash is which known one, and correct the car's place with them"""
        mine = np.full(len(x), -1)
        for turn in range(2):
            mine[:] = -1
            if not len(x):
                break
            wx, wy = self.car.world(x, y)
            near = np.nonzero(np.abs(self.s - self.at) < self.reach(75.0))[0]
            if not len(near):
                break
            d = np.hypot(wx[:, None] - self.p[near, 0][None], wy[:, None] - self.p[near, 1][None])
            j = d.argmin(1)
            back = d.argmin(0)
            ok = (back[j] == np.arange(len(x))) & (d[np.arange(len(x)), j] < np.minimum(0.48 * self.gap, 1.2 + 0.09 * r)) & (r < SEE_OLD)
            mine[ok] = near[j[ok]]
            if not ok.any():
                break
            if turn == 0:
                k = np.nonzero(ok)[0]
                if len(k) > 10:
                    k = k[np.argsort(r[k])[:10]]
                self.fix(x[k], y[k], far[k], side[k], look[k], r[k], mine[k])
        return mine

    def fix(self, x, y, far, side, look, r, who):
        X, n = self.X, len(x)
        c, s = math.cos(X[2]), math.sin(X[2])
        dx, dy = self.p[who, 0] - X[0], self.p[who, 1] - X[1]
        hx, hy = c * dx + s * dy, -s * dx + c * dy
        H = np.zeros((2 * n, 8))
        H[0::2, 0], H[0::2, 1], H[0::2, 2] = -c, -s, hy
        H[1::2, 0], H[1::2, 1], H[1::2, 2] = s, -c, -hx
        e = np.empty(2 * n)
        e[0::2], e[1::2] = x + AHEAD - hx, y - hy
        ca, sa = np.cos(look), np.sin(look)
        R = np.zeros((2 * n, 2 * n))
        i = np.arange(n) * 2
        own = np.linalg.inv(self.L[who] + np.eye(2) * 1e-3)                          # how unsure the known place is, turned into the car's axes
        T = np.array([[c, s], [-s, c]])
        own = T @ own @ T.T
        R[i, i] = ca * ca * far ** 2 + sa * sa * side ** 2 + own[:, 0, 0]
        R[i + 1, i + 1] = sa * sa * far ** 2 + ca * ca * side ** 2 + own[:, 1, 1]
        R[i, i + 1] = R[i + 1, i] = ca * sa * (far ** 2 - side ** 2) + own[:, 0, 1]
        g = np.empty(2 * n)
        g[0::2], g[1::2] = r * r / LENS[6] * PITCH_ERR * ca, r * r / LENS[6] * PITCH_ERR * sa
        R += np.outer(g, g)
        self.car.correct(H, e, R)

    def learn(self, D, x, y, far, side, look, r, mine, walls):
        """Known dashes: a little more exact. New ones: add them where the chain goes on."""
        k = np.nonzero(mine >= 0)[0]
        wx, wy = self.car.world(x, y)
        W = np.stack([wx, wy], 1)
        if len(k):
            M, j = self.info(far[k], side[k], look[k]), mine[k]
            if self.ring is None:
                new = self.L[j] * KEEP + M                                           # near sights are better: slowly forget the far ones
                self.L[j] *= KEEP
                self.p[j] = np.linalg.solve(new, self.L[j] @ self.p[j][:, :, None] + M @ W[k][:, :, None])[:, :, 0]
                self.L[j] = new
            self.n[j] += 1
        if self.ring is not None:
            return
        free = [i for i in np.argsort(r) if mine[i] < 0 and r[i] < SEE_NEW and D[i, 4] < 0.75]
        end = len(self.p) - 1
        for _ in range(8):                                                          # on from the end of the chain, dash by dash
            if not free:
                break
            e, a, last = self.p[-1], self.end_way(), self.end_way(False)
            ex, ey = self.to_car(e)
            q = W[free] - e
            d = np.hypot(q[:, 0], q[:, 1])
            b = np.arctan2(q[:, 1], q[:, 0])
            b, c = np.abs(wrap(b - a)), np.abs(wrap(b - last))                       # as the bend goes on, or straight on: a left bend may turn into a right one at once
            most = 1.75 * self.gap if ex > 6.0 else 1.75 * self.gap + 14.0           # the end is under the car already: some dashes were not seen
            bad = (d < 0.6 * self.gap) | (d > most) | (np.minimum(b, c) > 0.9)
            cost = 0.5 * (b + c) + 0.6 * np.abs(d / self.gap - 1.0) + 9e9 * bad
            i = int(np.argmin(cost))
            if cost[i] > 1e9:
                break
            f = free.pop(i)
            if self.crosses(walls, ex, ey, D[f]):
                continue
            self.add(len(self.p), W[f], self.info(far[f:f + 1], side[f:f + 1], look[f:f + 1])[0], self.s[-1] + d[i])
        for f in free:                                                              # a dash between two known ones that was missed before
            d = np.hypot(*(self.p - W[f]).T)
            i = int(d.argmin())
            if r[f] > 22 or d[i] < 0.45 * self.gap or d[i] > 1.2 * self.gap:
                continue
            for a, b in ((i - 1, i), (i, i + 1)):
                if a >= 0 and b < len(self.p):
                    g = self.p[b] - self.p[a]
                    G = float(np.hypot(*g))
                    z = float((W[f] - self.p[a]) @ g) / max(G, 1e-6)
                    off = abs(float((W[f] - self.p[a]) @ np.array([-g[1], g[0]]))) / max(G, 1e-6)
                    if G > 1.35 * self.gap and 0.3 * self.gap < z < G - 0.3 * self.gap and off < 0.35 + 0.12 * G:
                        self.add(b, W[f], self.info(far[f:f + 1], side[f:f + 1], look[f:f + 1])[0], self.s[a] + (self.s[b] - self.s[a]) * z / G)
                        break
        if len(self.p) >= 4:
            d = np.hypot(*np.diff(self.p[-25:], axis=0).T)
            self.gap = float(np.clip(np.median(d), 2.0, 11.0))

    def fix_side(self, x, y, off, err, most):
        """These points lie off cm beside the middle line (0 = on it): correct the car across the road and its direction, not along"""
        if not len(x) or len(self.p) < 3:
            return
        wx, wy = self.car.world(x, y)
        _, d, inside, nx, ny = self.beside(wx, wy)
        k = np.nonzero(inside & (np.abs(d - off) < most) & (np.hypot(x, y) < 24))[0]
        if not len(k):
            return
        k = k[np.linspace(0, len(k) - 1, min(len(k), 8)).astype(int)]
        off = np.broadcast_to(off, d.shape)[k]
        H = np.zeros((len(k), 8))
        H[:, 0], H[:, 1], H[:, 2] = nx[k], ny[k], -nx[k] * (wy[k] - self.X[1]) + ny[k] * (wx[k] - self.X[0])
        R = np.diag((err + 0.03 * np.hypot(x, y)[k]) ** 2) + 0.3 ** 2
        self.car.correct(H, off - d[k], R)

    def drop(self, D, x, y, mine, cx, cy):
        """A dash that is not there when the car comes near was none (a sign, the edge of the board, another lane): out, with all that was built on it."""
        if self.ring is not None:
            return
        base = max(0, len(self.p) - 14)
        a, b = self.to_car(self.p[base:].T)
        a = a - AHEAD
        inside = (a > 7.5) & (a < 17.0) & (np.abs(b) < 0.55 * a)                     # there the camera sees every real dash
        seen = np.isin(np.arange(base, len(self.p)), mine)
        if len(cx):                                                                  # half of it is still in the picture
            seen |= np.hypot(a[:, None] - cx[None], b[:, None] - cy[None]).min(1) < 0.7 * self.gap
        for i in np.nonzero(inside)[0]:
            j = base + i
            self.hit[j] += ((1.0 if seen[i] else 0.0) - self.hit[j]) * 0.2
            self.sure[j] += int(seen[i])
        view = (a > 6.0) & (np.hypot(a, b) < 27.0) & (np.abs(b) < 1.2 * a)             # further away: in the picture, but not always found
        self.miss[base:] = np.where(seen, 0, self.miss[base:] + (view & seen.any()))
        for i in np.nonzero(view)[0]:                                                # only known from far and now not there: the wrong way on
            if self.miss[base + i] >= 4 and self.sure[base + i] < 3 and len(self.p) > 3:
                for q in range(len(self.p) - 1, base + i - 1, -1):
                    if self.sure[q] < 3 and len(self.p) > 3:
                        self.cut(q)
                        mine[mine == q] = -1
                        mine[mine > q] -= 1
                return
        for i in np.nonzero(inside)[0]:
            j = base + i
            if self.hit[j] < 0.22:
                for q in range(len(self.p) - 1, j, -1):
                    if self.sure[q] < 3:
                        self.cut(q)
                        mine[mine == q] = -1
                        mine[mine > q] -= 1
                if len(self.p) > 3:
                    self.cut(j)
                    mine[mine == j] = -1
                    mine[mine > j] -= 1
                break

    def cut(self, j):
        self.p, self.L, self.n, self.s = np.delete(self.p, j, 0), np.delete(self.L, j, 0), np.delete(self.n, j), np.delete(self.s, j)
        self.hit, self.sure, self.miss = np.delete(self.hit, j), np.delete(self.sure, j), np.delete(self.miss, j)

    def add(self, i, p, L, s):
        self.p, self.L = np.insert(self.p, i, p, 0), np.insert(self.L, i, L, 0)
        self.n, self.s = np.insert(self.n, i, 1), np.insert(self.s, i, s)
        self.hit, self.sure, self.miss = np.insert(self.hit, i, 0.6), np.insert(self.sure, i, 0), np.insert(self.miss, i, 0)

    def to_car(self, p):
        c, s = math.cos(self.X[2]), math.sin(self.X[2])
        dx, dy = p[0] - self.X[0], p[1] - self.X[1]
        return c * dx + s * dy, -s * dx + c * dy

    def crosses(self, walls, ex, ey, d):
        """Is there a solid line between the end of the chain and this dash? Then it belongs to another lane."""
        if walls is None:
            return False
        if ex - AHEAD < 5.0:
            ex, ey = AHEAD + 5.0, ey * 0.5
        u, v = picture(ex - AHEAD, ey)
        k = np.linspace(0.08, 0.92, 40)
        a, b = (u + k * (d[0] - u)).astype(int), (v + k * (d[1] - v)).astype(int)
        ok = (a >= 0) & (a < 640) & (b >= 0) & (b < 360)
        return bool(walls[b[ok], a[ok]].any())

    def end_way(self, bend=True):
        """Where the chain leads at its end, with the bend it has there or without"""
        k = min(len(self.p), 5)
        if k < 2:
            return float(self.X[2])
        q = self.p[-k:]
        a = np.unwrap(np.arctan2(*np.diff(q, axis=0).T[::-1]))
        if len(a) < 2 or not bend:
            return float(a[-1])
        turn = float(np.clip(np.mean(np.diff(a)), -0.6, 0.6))
        return float(np.mean(a + turn * np.arange(len(a) - 1, -1, -1)) + 0.9 * turn)

    # ---- the solid lines
    def use_lines(self, lines, sure):
        """Where the solid lines are, beside the middle; and a small correction of the car's place across the road.  sure = dashes fit in this picture"""
        if len(lines) < 3 or len(self.p) < 3:
            return
        x, y = self.on_floor(np.asarray(lines, float))
        r = np.hypot(x, y)
        ok = (r < 24) & (x > 3)
        if ok.sum() < 3:
            return
        x, y, r = x[ok], y[ok], r[ok]
        wx, wy = self.car.world(x, y)
        s, d, i, nx, ny = self.beside(wx, wy)
        good = (np.abs(d) > 5.0) & (np.abs(d) < 14.0) & i
        for k, sign in ((0, 1.0), (1, -1.0)):
            m = good & (sign * d > 0)
            if self.half[k] is not None:
                m &= np.abs(np.abs(d) - self.half[k]) < 2.5
            if m.any() and sure:
                b, w = self.place(s[m]), 1.0 / (0.3 + 0.03 * r[m]) ** 2
                q, n = np.unique(b, return_inverse=True)
                w1, w2 = np.bincount(n, w), np.bincount(n, w * np.abs(d[m]))
                old = np.minimum(self.wide[k, q, 1], 60.0)
                self.wide[k, q, 0], self.wide[k, q, 1] = (self.wide[k, q, 0] * old + w2) / (old + w1), old + w1
                self.edge[k] += list(zip(s[m].tolist(), np.abs(d[m]).tolist()))
                if len(self.edge[k]) > 40:
                    self.half[k] = float(np.median([q[1] for q in self.edge[k][-400:]]))
                if len(self.edge[k]) > 6000:
                    self.edge[k] = self.edge[k][-5000:]
            if self.half[k] is not None and len(self.edge[k]) > 200:                 # the solid line is always in the picture, also when a tight bend hides the dashes
                known = self.wide[k, self.place(s[m]), 1] > 12.0 if self.ring is not None else np.zeros(int(m.sum()), bool)
                if known.sum() >= 3:                                                 # second lap: how wide the road is here is known
                    self.fix_side(x[m][known], y[m][known], sign * self.wide[k, self.place(s[m]), 0][known], 0.8, 1.8)
                elif not sure:
                    self.fix_side(x[m], y[m], sign * self.half[k], 1.0, 1.8)

    def place(self, s):
        """cm along the road -> number in the table of widths"""
        return ((s % self.ring if self.ring is not None else s) / WIDE_STEP).astype(int) % WIDE_N

    def width(self, s, usual):
        """Distance from the middle to the solid lines left and right at these places: as seen there, or the usual one"""
        b, out = self.place(np.maximum(np.asarray(s, float), 0.0) if self.ring is None else np.asarray(s, float)), []
        for k in (0, 1):
            h = self.half[k] or self.half[1 - k] or usual
            w = np.clip(self.wide[k, b, 1] / 12.0, 0.0, 1.0)
            z = np.clip(self.wide[k, b, 0], h - 2.2, h + 2.2) * w + h * (1 - w)
            out.append(np.convolve(np.r_[z[0], z, z[-1]], [0.25, 0.5, 0.25], "valid") if len(z) > 2 else z)
        return out

    def beside(self, wx, wy):
        """Points of the map -> cm along the chain, cm beside it (+ = left), really beside a known piece?, normal"""
        near = np.nonzero(np.abs(self.s - self.at) < self.reach(60.0))[0]
        if len(near) < 2:
            near = np.arange(max(0, len(self.p) - 6), len(self.p))
        a, b = near[:-1], near[1:]
        A, G = self.p[a], self.p[b] - self.p[a]
        n = np.maximum(np.hypot(G[:, 0], G[:, 1]), 1e-6)
        T = G / n[:, None]
        qx, qy = wx[:, None] - A[None, :, 0], wy[:, None] - A[None, :, 1]
        z = np.clip(qx * T[:, 0] + qy * T[:, 1], 0, n)
        fx, fy = qx - z * T[:, 0], qy - z * T[:, 1]
        i = (fx * fx + fy * fy).argmin(1)
        k = np.arange(len(wx))
        d = -fx[k, i] * T[i, 1] + fy[k, i] * T[i, 0]
        z = z[k, i]
        return self.s[a[i]] + z, d, (z > 0.02) & (z < n[i] - 0.02) & (n[i] < 2.2 * self.gap), -T[i, 1], T[i, 0]

    # ---- the car on the road
    def where(self):
        """cm along the chain, cm beside it"""
        if len(self.p) < 2:
            return
        old = self.at
        s, d, *_ = self.beside(self.X[0:1], self.X[1:2])
        self.at, self.off = float(s[0]), float(d[0])
        if self.at <= self.s[0] + 0.05 and self.ring is None:                        # before the first dash
            ex, _ = self.to_car(self.p[0])
            self.at = float(self.s[0] - max(ex, 0.0))
        elif self.at >= self.s[-1] - 0.05 and self.ring is None:                     # past the last one
            ex, _ = self.to_car(self.p[-1])
            self.at = float(self.s[-1] + max(-ex, 0.0))
        d = self.at - old
        if self.ring is not None:                                                    # round and round
            S = self.ring
            d = (d + S / 2) % S - S / 2
            self.at %= S
        self.way += d

    def reach(self, cm):
        return cm if self.ring is None else min(cm, 0.45 * self.ring)

    # ---- the whole track
    def even(self, a, b, step=2.5):
        """The chain between cm a and b as points with equal steps (complex numbers) and their direction"""
        s = np.arange(a, b + 1e-6, step)
        z = np.interp(s, self.s, self.p[:, 0]) + 1j * np.interp(s, self.s, self.p[:, 1])
        d = np.unwrap(np.angle(np.gradient(z)))
        return s, z, d

    def close(self, piece=80.0):
        """Has the car come round? The last piece of road is laid on the road from before: where it fits, and only there, the lap is closed."""
        e = len(self.p) - 1
        while e > 0 and self.sure[e] < 4:                                            # only dashes that were seen well
            e -= 1
        if e < 20 or self.s[e] - self.s[0] < piece + 110:
            return
        s, z, d = self.even(self.s[0], self.s[e])
        m = int(piece / 2.5)
        P = z[-m:] - z[-m:].mean()
        ends = np.arange(m, len(z) - int(110 / 2.5))
        if len(ends) < 3:
            return
        W = np.lib.stride_tricks.sliding_window_view(z, m)[ends - m]
        W = W - W.mean(1, keepdims=True)
        c = (np.conj(W) * P).sum(1)                                                  # turning that lays the old piece on the new one
        off = np.sqrt(np.maximum(((np.abs(P) ** 2).sum() + (np.abs(W) ** 2).sum(1) - 2 * np.abs(c)) / m, 0))
        once = np.abs(np.abs(d[-m // 2] - d[ends - m // 2]) - 2 * math.pi) < 0.9       # one full turn between them
        if not once.any():
            return
        off = np.where(once, off, 99.0)
        j = int(off.argmin())
        others = np.abs(np.arange(len(off)) - j) > 2
        if off[j] > 1.1 or (others & once).any() and off[others].min() < max(1.7 * off[j], off[j] + 0.5):
            return
        self.join(e, s[-1] - s[ends[j] - 1], c[j] / abs(c[j]), z[-m:].mean() - c[j] / abs(c[j]) * z[ends[j] - m:ends[j]].mean(), piece)

    def join(self, e, lap, turn, shift, piece):
        """The piece fits: which dash is which, spread the small error over the lap, close the ring"""
        Z = self.p[:, 0] + 1j * self.p[:, 1]
        new = np.nonzero((self.s > self.s[e] - piece) & (np.arange(len(Z)) <= e))[0]
        old = np.nonzero(self.s < self.s[e] - 0.6 * lap)[0]
        for _ in range(2):
            D = np.abs(Z[new][:, None] - (turn * Z[old] + shift)[None])
            k = D.argmin(1)
            ok = D[np.arange(len(new)), k] < 0.42 * self.gap
            if ok.mean() < 0.6 or ok.sum() < 6:
                return
            a, b = Z[old[k[ok]]], Z[new[ok]]
            c = (np.conj(a - a.mean()) * (b - b.mean())).sum()
            turn = c / abs(c)
            shift = b.mean() - turn * a.mean()
        i1, i0 = int(new[ok][-1]), int(old[k[ok]][-1])                               # the same dash, one lap apart
        g = np.diff(Z[i0:i1 + 1])
        f = (np.cumsum(np.abs(g)) - np.abs(g) / 2) / np.abs(g).sum()
        g = g * np.exp(-1j * np.angle(turn) * f)
        g = g - g.sum() * np.abs(g) / np.abs(g).sum()
        q = Z[i0] + np.cumsum(g)
        size = np.cumsum(np.abs(g))
        S = float(size[-1])
        i = min(max(int(np.searchsorted(self.s, self.at)), i0 + 1), i1)              # where the car is now: the same place beside the same dashes
        a, b = Z[i] - Z[i - 1], g[i - i0 - 1]
        self.carry(Z[i], q[i - i0 - 1], b / abs(b) / (a / abs(a)))
        self.track = (q, size, S)
        c = (np.arange(WIDE_N) + 0.5) * WIDE_STEP                                    # the widths now belong to the ring
        k, new = np.nonzero((c > self.s[i0]) & (c < self.s[i1]))[0], np.zeros_like(self.wide)
        b = (np.interp(c[k], self.s[i0:i1 + 1], np.r_[0.0, size]) % S / WIDE_STEP).astype(int)
        new[:, b] = self.wide[:, k]
        self.wide = new
        self.lap_no = round((self.s[i1] - self.s[i0]) / S)
        self.at = float(size[i - i0 - 1] + self.at - self.s[i])
        self.lay(q, size, S)

    def carry(self, old, new, turn):
        """The car keeps its place beside the dash old when the map is moved so that this dash comes to new"""
        X, P = self.car.X, self.car.P
        z = new + turn * (X[0] + 1j * X[1] - old)
        X[0], X[1], X[2] = z.real, z.imag, X[2] + np.angle(turn)
        T = np.eye(8)
        T[0:2, 0:2] = [[turn.real, -turn.imag], [turn.imag, turn.real]]
        self.car.P = T @ P @ T.T + np.diag([0.3, 0.3, 0.001, 0, 0, 0, 0, 0])

    def lay(self, q, size, S):
        """The closed track three times in a row, so that the car always has road behind and before it"""
        p, n = np.stack([q.real, q.imag], 1), len(q)
        self.p, self.s = np.tile(p, (3, 1)), np.concatenate([size - S, size, size + S])
        self.L, self.n = np.tile(np.eye(2) * 6.0, (3 * n, 1, 1)), np.full(3 * n, 9)
        self.hit, self.sure, self.miss, self.ring, self.bad = np.ones(3 * n), np.full(3 * n, 9), np.zeros(3 * n, int), S, 0.0
        self.at %= S
        self.gap = float(np.median(np.abs(np.diff(q))))

    def find(self, piece=60.0):
        """The track is known but not where the car is: lay the last piece of road on it"""
        e = len(self.p) - 1
        while e > 0 and self.sure[e] < 3:
            e -= 1
        if e < 8 or self.s[e] - self.s[0] < piece:
            return
        q, size, S = self.track
        n = int(round(S / 2.5))
        g = np.arange(n) * S / n
        Q = np.interp(g, np.r_[0, size], np.r_[q[-1], q].real) + 1j * np.interp(g, np.r_[0, size], np.r_[q[-1], q].imag)
        _, z, _ = self.even(self.s[e] - piece, self.s[e], S / n)
        m = len(z)
        W = np.stack([np.roll(Q, -k)[:m] for k in range(n)])
        P, C = z - z.mean(), W.mean(1, keepdims=True)
        c = (np.conj(P) * (W - C)).sum(1)
        off = np.sqrt(np.maximum(((np.abs(P) ** 2).sum() + (np.abs(W - C) ** 2).sum(1) - 2 * np.abs(c)) / m, 0))
        j = int(off.argmin())
        away = np.abs((np.arange(n) - j + n // 2) % n - n // 2) > 2
        if off[j] > 1.1 or off[away].min() < max(1.7 * off[j], off[j] + 0.5):
            return
        turn = c[j] / abs(c[j])
        end = float((g[j] + (m - 1) * S / n) % S)
        Z = self.p[e, 0] + 1j * self.p[e, 1]
        self.carry(Z, C[j, 0] + turn * (Z - z.mean()), turn)
        self.at = (end + self.at - self.s[e]) % S
        self.lay(q, size, S)

    def check(self, t, r, mine, chain):
        """On the known track: do the pictures still fit? If not for a while, the place is wrong: learn anew what is ahead, look for the place again."""
        near = r < 20
        if near.sum() >= 2:
            fits = (mine[near] >= 0).mean()
            self.bad = max(0.0, self.bad + (0.12 if fits < 0.4 else 0.03 if fits < 0.67 else -0.1))
            if self.bad > 1.0:
                self.fresh()
                self.lost += 1
                self.t_near = t

    def path(self, back=14.0, ahead=60.0, step=0.5, smooth=2.6):
        """The middle line around the car as a smooth curve: x, y, direction, bend, and up to which cm ahead of the car dashes were really seen"""
        k = np.nonzero((self.s > self.at - back - 22) & (self.s < self.at + ahead + 10))[0]
        if len(k) < 2:
            return None
        s, p = self.s[k], self.p[k]
        a = min(self.at - back, float(s[-1]) - 5.0)                                  # begins on the known part, also when the car is far past its end
        skip = int(round((self.at - back - a) / step))
        w = np.trace(np.linalg.inv(self.L[k] + np.eye(2) * 1e-3), axis1=1, axis2=2) + 0.05          # unsure places count less
        return tuple(q[skip:] for q in curve(s, p, w, self.at - back - skip * step, self.at + ahead, step, smooth, self.gap)), float(s[-1] - self.at)


def curve(s, p, w, a, b, step, smooth, gap):
    """A smooth curve near the points p (at cm s, unsureness w), from a to b; past the points it goes on with the last bend."""
    g = np.arange(a, b + step / 2, step)
    # direction and bend as a cubic spline would be too nervous: weighted local parabola for x(s) and y(s)
    h = np.maximum(smooth, 1.15 * gap)
    lo, hi = s[0], s[-1]
    c = np.clip(g, lo, hi)
    u = (s[None] - c[:, None]) / h
    K = np.exp(-0.5 * u * u) / w[None]
    Z = np.stack([np.ones_like(u), u, u * u], 2)
    A = np.einsum("ij,ijk,ijl->ikl", K, Z, Z) + np.diag([1e-9, 1e-9, 0.02])[None] * K.sum(1)[:, None, None]
    B = np.einsum("ij,ijk,jm->ikm", K, Z, p)
    C = np.linalg.solve(A, B)
    q, v, m = C[:, 0], C[:, 1] / h, 2 * C[:, 2] / h ** 2
    n = np.maximum(np.hypot(v[:, 0], v[:, 1]), 1e-6)
    th, k = np.unwrap(np.arctan2(v[:, 1], v[:, 0])), (v[:, 0] * m[:, 1] - v[:, 1] * m[:, 0]) / n ** 3
    k = np.clip(k, -0.095, 0.095)
    for rng, sign in ((np.nonzero(g > hi)[0], 1), (np.nonzero(g < lo)[0][::-1], -1)):               # past the known part: an arc
        if len(rng):
            j = rng[0] - sign
            if 0 <= j < len(g):
                ka = float(np.mean(k[max(0, j - 8):j + 1])) if sign > 0 else 0.0
                d = np.arange(1, len(rng) + 1) * step * sign
                t = th[j] + ka * d
                q[rng, 0], q[rng, 1] = q[j, 0] + np.cumsum(np.cos(t - ka * step * sign / 2)) * step * sign, q[j, 1] + np.cumsum(np.sin(t - ka * step * sign / 2)) * step * sign
                th[rng], k[rng] = t, ka
    return q[:, 0], q[:, 1], th, k
