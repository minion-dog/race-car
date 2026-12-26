"""The best way through a road: for every place in the lane the best steering, worked out backwards from the end of the known road (dynamic programming).
It keeps the car inside the lane with the bends this car can really drive, takes the short inside line and goes wide before a tight bend by itself.
The same code drives the piece of road the car sees now and the whole track once it knows it.

    w = Way(k, left, right, limits, closed)     k = bend of the middle line every STEP cm, left/right = distance to the solid lines
    w.steer(s, n, a, now)                       at cm s, n cm left of the middle, turned a (rad, + = left) against the road: the bend to drive (1/cm)
    w.roll(s, n, a, length)                     the way the car will take: s, n, bend"""
import math

import numpy as np

STEP = 2.0                                                    # cm of road from one table to the next
N = np.linspace(-8.0, 8.0, 17, dtype=np.float32)              # cm beside the middle (+ = left)
A = np.linspace(-1.1, 1.1, 19, dtype=np.float32)              # direction against the road (rad)
TIGHT = 0.07                                                  # the tightest bend the car can drive (1/cm)
KN = 9                                                        # steering positions that are tried
BODY, MIDDLE = 1.9, 1.9                                       # half the width of the car; from its rear axle to its middle (cm, as the camera measures)
PRICE = dict(long=1.0, full=0.0, spare=0.5, bend=0.35, middle=0.004, edge=3.0, out=12.0, end_n=0.22, end_a=22.0, change=60.0)


class Way:
    def __init__(self, k, left, right, limits, closed=False, now=True, pace=None, aim=0.0, **price):
        """pace = (speed in a bend of TIGHT, speed on a straight): then the best way is the one that takes the least time, not the shortest.
        aim = cm left of the middle where it likes to be (price "middle")"""
        self.c, self.pace = dict(PRICE, **price), pace
        self.k = np.asarray(k, np.float32)
        self.n = len(self.k)
        self.left, self.right = np.broadcast_to(np.float32(left), self.k.shape), np.broadcast_to(np.float32(right), self.k.shape)
        self.aim = np.broadcast_to(np.float32(aim), self.k.shape)
        self.kl, self.kr, self.closed = float(limits[0]), float(limits[1]), closed    # tightest bend left and right (1/cm)
        self.K = np.linspace(-self.kr, self.kl, KN, dtype=np.float32)
        if now:
            for _ in self.work():
                pass

    def edge(self, n, i):
        """Price of being too near to a solid line, or over it"""
        c = self.c
        l, r = self.left[i], self.right[i]
        free_l, free_r = max(l - BODY - c["spare"], 0.5), max(r - BODY - c["spare"], 0.5)
        x = np.maximum(np.maximum(n - free_l, -n - free_r), 0)
        y = np.maximum(np.maximum(n - (l - 0.6), -n - (r - 0.6)), 0)
        return c["edge"] * x * x + c["out"] * y * y + c["middle"] * (n - self.aim[i]) ** 2

    def slow(self, k):
        """How much more a cm costs with bend k"""
        if self.pace is None:
            c, q = self.c, np.where(k > 0, k / self.kl, -k / self.kr)                 # full = the last 15 % of the steering are only for need: with them gone nothing can be put right any more
            return c["long"] + c["bend"] * (k / max(self.kl, self.kr)) ** 2 + c["full"] * np.maximum(q - 0.85, 0) ** 2 / 0.0225
        return self.pace[1] / hold(k, *self.pace) + 0.1 * (k / max(self.kl, self.kr)) ** 2

    def move(self, n, a, k, i, h):
        """Drive on h cm of road with bend k: new n, new a, cm driven"""
        q = np.maximum(1 - n * self.k[i], 0.25) * h
        m = a + 0.5 * (k * q - self.k[i] * h)
        m = np.clip(m, -1.25, 1.25)
        d = q / np.cos(m)
        return n + q * np.tan(m), a + k * d - self.k[i] * h, d

    def value(self, V, n, a):
        x, y = (n - N[0]) / (N[1] - N[0]), (a - A[0]) / (A[1] - A[0])
        i, j = np.clip(x.astype(np.int32), 0, len(N) - 2), np.clip(y.astype(np.int32), 0, len(A) - 2)
        p, q = np.clip(x - i, 0, 1), np.clip(y - j, 0, 1)
        f, z = V.ravel(), i * len(A) + j
        far = np.maximum(np.abs(n) - 8.0, 0) * 30 + np.maximum(np.abs(a) - 1.1, 0) * 200
        return (1 - p) * ((1 - q) * f[z] + q * f[z + 1]) + p * ((1 - q) * f[z + len(A)] + q * f[z + len(A) + 1]) + far

    def work(self):
        """All tables, from the end backwards. It stops after every step, so that a whole track can be worked out a bit at a time."""
        n, a, k = N[:, None, None], A[None, :, None], self.K[None, None, :]
        n, a, k = (np.ascontiguousarray(np.broadcast_to(q, (len(N), len(A), KN))).ravel() for q in (n, a, k))
        c = self.c
        bend = self.slow(k)
        V = (c["end_n"] * (N[:, None] - self.aim[-1]) ** 2 + c["end_a"] * A[None, :] ** 2).astype(np.float32)
        self.V = np.empty((self.n + 1, len(N), len(A)), np.float32)
        self.V[self.n] = V
        for turn in range(2 if self.closed else 1):
            for i in range(self.n - 1, -1, -1):
                n2, a2, d = self.move(n, a, k, i, STEP)
                cost = d * bend + self.edge(n2 + MIDDLE * np.sin(a2), i) * STEP + self.value(V, n2, a2)
                V = cost.reshape(len(N), len(A), KN).min(2)
                self.V[i] = V
                yield
            if self.closed:
                V = V - V.min()
                self.V[self.n] = V

    def table(self, s):
        """The price table at cm s"""
        x = s / STEP
        if self.closed:
            i = int(math.floor(x)) % self.n
            f = x - math.floor(x)
            return (1 - f) * self.V[i] + f * self.V[i + 1]
        x = min(max(x, 0.0), self.n - 1e-3)
        i = int(x)
        return (1 - (x - i)) * self.V[i] + (x - i) * self.V[i + 1]

    def at(self, s):
        i = int(s / STEP)
        return i % self.n if self.closed else min(max(i, 0), self.n - 1)

    def steer(self, s, n, a, now=None, h=3.0):
        k = np.linspace(-self.kr, self.kl, 49)
        i = self.at(s + 0.5 * h)
        n2, a2, d = self.move(float(n), float(a), k, i, h)
        cost = d * self.slow(k) + self.edge(n2 + MIDDLE * np.sin(a2), i) * h + self.value(self.table(s + h), n2, a2)
        if now is not None:
            cost = cost + self.c["change"] * (k - now) ** 2 / (self.kl * self.kr) * 0.01
        j = int(cost.argmin())
        if 0 < j < len(k) - 1:                                                       # between the tried positions: the lowest point of a parabola
            a0, b0, c0 = cost[j - 1], cost[j], cost[j + 1]
            w = a0 - 2 * b0 + c0
            return float(k[j] + (0.5 * (a0 - c0) / w if w > 1e-9 else 0.0) * (k[1] - k[0]))
        return float(k[j])

    def roll(self, s, n, a, length, h=2.0):
        out, now = [], None
        for _ in range(int(length / h)):
            k = self.steer(s, n, a, now, h)
            now = k
            out.append((s, n, k))
            n, a, _ = self.move(n, a, k, self.at(s + 0.5 * h), h)
            n, a = float(np.clip(n, -12, 12)), float(np.clip(a, -1.2, 1.2))
            s += h
        self.last = s, n, a
        return np.array(out).reshape(-1, 3)


def hold(k, slow, fast):
    """The speed that pulls the car sideways as much as slow does in a bend of TIGHT: a bend half as tight can be driven 1.4 times as fast"""
    return np.minimum(fast, slow * np.sqrt(TIGHT / np.maximum(np.abs(k), 1e-4)))


def speeds(k, slow, fast, brake=60.0, closed=False, end=None, pace=1.0):
    """Speed for every step of a way with bends k: fast where it is straight, slow in the bends, braking in time. pace = learned factor for every step"""
    v = hold(k, slow, fast) * pace
    if end is not None:
        v[-1] = min(v[-1], end)
    for _ in range(2 if closed else 1):
        for i in range(len(v) - (1 if closed else 2), -1, -1):
            v[i] = min(v[i], math.sqrt(v[(i + 1) % len(v)] ** 2 + 2 * brake * STEP))
    return v


GRIP_PRICE = 20.0                                             # price of a bend that is too tight for the speed: no wall, in need it may be done
LATE = 0.03                                                   # s that are not known about the delay: a fast car needs so much more room beside it


def own_line(x, y, S, step=0.5):
    """The closed middle line, a point every step cm of the chain (as lane.path(0, S) gives it), S = its length in the cm of the chain -> its own direction at
    every point, and for each step of the tables the bend and how long it really is. The direction that a parabola through the dashes gives (path()) is up to
    0.1 rad beside the direction in which the points really go on, and the bends are cut: in a U-turn the car then ends 1 to 2 cm beside the planned way."""
    m, n = int(math.ceil(S / step - 0.5)), int(round(S / STEP))                      # the points after m are the beginning once more
    s = np.arange(m + 1) * step
    s[m] = S
    x, y = np.r_[x[:m], x[0]], np.r_[y[:m], y[0]]
    d, g = np.hypot(np.diff(x), np.diff(y)), np.unwrap(np.arctan2(np.diff(y), np.diff(x)))
    turn = 2 * math.pi * round((g[-1] - g[0]) / (2 * math.pi))
    g = np.r_[g[-2:] - turn, g, g[:2] + turn]
    g = np.convolve(g, np.ones(4) / 4, "valid")                                      # at the points: the middle of the two steps before and the two after
    e = np.arange(n + 1) * S / n
    return g[:m], np.diff(np.interp(e, s, g)) / STEP, np.diff(np.interp(e, s, np.r_[0, np.cumsum(d)])) / STEP


class Race(Way):
    """The whole closed track with the speed as a part of the search: a longer way wins if it is faster, and slowing down and getting up to speed again cost the time they really take.

        r = Race(k, left, right, limits, top, grip)   top = highest speed (cm/s), grip = most v * v * |bend| (cm/s2)
        for _ in r.work(): pass                       a bit at a time
        r.time, r.side, r.bend, r.v                   the best steady lap: seconds; cm left of the middle, bend and speed for every STEP cm
        r.steer(s, n, a, v, now)                      the bend to drive now
        r.gas(s, v)                                   the speed to look up in the throttle table now"""

    def __init__(self, k, left, right, limits, top, grip, long=1.0, strong=76.0, up=0.45, gently=60.0, late=LATE, levels=8, creep=0.7, places=17, turns=19, wide=8.0, slant=1.1, **price):
        super().__init__(k, left, right, limits, True, False, None, 0.0, **price)
        self.long = np.broadcast_to(np.float32(long), self.k.shape)                  # how long a step of the middle line really is, in STEP
        self.top, self.grip, self.strong, self.up, self.gently, self.late = top, grip, max(strong, top + 1.0), up, gently, late
        self.N, self.A = np.linspace(-wide, wide, places, dtype=np.float32), np.linspace(-slant, slant, turns, dtype=np.float32)
        self.sums = np.cumsum(np.r_[[[0, 0]], np.stack([self.k, self.long], 1).astype(float)], 0) * STEP       # turning and length of the middle line up to each step
        slowest = min(creep ** 2 * grip / max(self.kl, self.kr), 0.6 * top * top)      # where little room is left it may be slower than the grip allows
        self.E = np.linspace(slowest, top * top, levels, dtype=np.float32)           # speed squared: over a cm of road it changes by 2 x acceleration, at any speed

    def road(self, s, h):
        """How much the middle line turns, and how long it is, from s to s + h"""
        x = np.array([s, s + h]) / STEP
        r = np.floor(x)
        i, f = r.astype(int), (x - r)[:, None]
        q = self.sums[i % self.n] * (1 - f) + self.sums[i % self.n + 1] * f
        q = q[1] - q[0] + (i[1] // self.n - i[0] // self.n) * self.sums[-1]
        return float(q[0]), float(q[1])

    def along(self, n, a, k, turn, long):
        """Drive on with bend k beside a piece of road that turns so much and is so long: new n, new a, cm driven"""
        q = np.maximum(long - n * turn, 0.25 * long)
        m = np.clip(a + 0.5 * (k * q - turn), -1.25, 1.25)
        d = q / np.cos(m)
        return n + q * np.tan(m), a + k * d - turn, d

    def near(self, n, i, v):
        """Price of being too near to a solid line at speed v (cm at top speed, for each cm of road)"""
        c, l, r = self.c, self.left[i], self.right[i]
        want = BODY + c["spare"] + self.late * v
        x = np.maximum(n - np.maximum(l - want, 0.5), -n - np.maximum(r - want, 0.5))
        x = np.maximum(x, 0, out=x)
        y = np.maximum(np.maximum(n - (l - 0.6), -n - (r - 0.6)), 0)
        x *= x
        x *= c["edge"]
        return x + (c["out"] * y * y + c["middle"] * n * n)

    def change(self, d):
        """Speeding up as hard as it can and slowing down gently for d cm: how the prices of the speeds mix, and what the time costs"""
        E, v, out = self.E.astype(float), np.sqrt(self.E.astype(float)), []
        for g in ((self.strong - v) / self.up, np.full(len(E), -self.gently)):
            e = np.clip(E + 2 * g * d, E[0], E[-1])
            out.append((np.stack([np.interp(e, E, q) for q in np.eye(len(E))]).astype(np.float32), (2 * d * self.top / (v + np.sqrt(e))).astype(np.float32)))
        return out

    def work(self):
        E, v, N, A = self.E, np.sqrt(self.E), self.N, self.A
        b = self.grip / E                                                            # the tightest bend at each of these speeds: exactly these bends are tried
        K = np.unique(np.round(np.r_[-np.minimum(b, self.kr), -0.5 * b[-1], 0, 0.5 * b[-1], np.minimum(b, self.kl)], 4)).astype(np.float32)
        nk, ne, na, size = len(K), len(E), len(A), len(N) * len(A)
        n, a, k = (np.ascontiguousarray(np.broadcast_to(q, (len(N), na, nk))).ravel() for q in (N[:, None, None], A[None, :, None], K[None, None, :]))
        over = GRIP_PRICE * np.maximum(np.abs(k)[:, None] * E / self.grip - 1, 0) ** 2 + self.top / v
        short, long = self.change(1.0), self.change(3.0)                             # a step is between 1 and 3 cm long, inside or outside in the bend
        V = np.zeros((size, ne), np.float32)
        self.V = np.zeros((self.n + 1, size, ne), np.float32)
        for turn in range(2):
            for i in range(self.n - 1, -1, -1):
                n2, a2, d = self.along(n, a, k, STEP * self.k[i], STEP * self.long[i])
                x, y = (n2 - N[0]) / (N[1] - N[0]), (a2 - A[0]) / (A[1] - A[0])
                p, q = np.clip(x.astype(np.int32), 0, len(N) - 2), np.clip(y.astype(np.int32), 0, na - 2)
                x, y, z = np.clip(x - p, 0, 1).astype(np.float32), np.clip(y - q, 0, 1).astype(np.float32), p * na + q
                W = V.take(z, 0)
                W *= ((1 - x) * (1 - y))[:, None]
                for w, j in (((1 - x) * y, 1), (x * (1 - y), na), (x * y, na + 1)):
                    U = V.take(z + j, 0)
                    U *= w[:, None]
                    W += U
                best, f = d[:, None] * over, ((d - 1.0) * 0.5)[:, None]
                hold = d[:, None] * (self.top / v)
                grip = best - hold
                hold += W
                for (M0, t0), (M1, t1) in zip(short, long):                          # the price is nearly a straight line in the length of the step
                    lo, hi = W @ M0, W @ M1
                    lo += t0
                    hi += t1
                    hi -= lo
                    hi *= f
                    hi += lo
                    np.minimum(hold, hi, out=hold)
                hold += grip
                hold += STEP * self.near((n2 + MIDDLE * np.sin(a2))[:, None], i, v)
                hold += (np.maximum(np.abs(n2) - N[-1], 0) * 30 + np.maximum(np.abs(a2) - A[-1], 0) * 200)[:, None]
                V = hold.reshape(size, nk, ne).min(1)
                self.V[i] = V
                yield
            V = V - V.min()
            self.V[self.n] = V
        at, out = (0.0, 0.0, 0.0, 0.7 * self.top), []
        for i in range(2 * self.n):                                                  # drive it twice in thought
            at = self.go(*at, out)
            if i % 6 == 0:
                yield
        out = np.array(out[-self.n:])
        self.side, self.bend = out[:, 1], out[:, 2]
        self.v, self.time = self.fastest(out)

    def go(self, s, n, a, v, out):
        """One step along the best way"""
        k = self.steer(s, n, a, v, out[-1][2] if out else None, STEP)
        n2, a2, d = self.along(n, a, k, *self.road(s, STEP))
        e = np.clip(v * v + 2 * d * np.linspace(-self.gently, (self.strong - v) / self.up, 9), self.E[0], self.E[-1])
        cost = 2 * d * self.top / (v + np.sqrt(e)) + GRIP_PRICE * STEP * np.maximum(abs(k) * e / self.grip - 1, 0) ** 2 + self.rest(self.table(s + STEP), n2, a2, e)
        out.append((s, n, k, v, d, n + MIDDLE * math.sin(a)))
        return s + STEP, float(np.clip(n2, -12, 12)), float(np.clip(a2, -1.2, 1.2)), float(math.sqrt(e[int(cost.argmin())]))

    def rest(self, T, n, a, e):
        """What is still to come, from the table T: between its places, directions and speeds"""
        N, A = self.N, self.A
        x, y, z = (n - N[0]) / (N[1] - N[0]), (a - A[0]) / (A[1] - A[0]), (e - self.E[0]) / (self.E[1] - self.E[0])
        i, j, l = (np.clip(np.asarray(q).astype(int), 0, m - 2) for q, m in ((x, len(N)), (y, len(A)), (z, len(self.E))))
        x, y, z = np.clip(x - i, 0, 1), np.clip(y - j, 0, 1), z - l
        f, ne, w = T.ravel(), len(self.E), ((1 - x) * (1 - y), (1 - x) * y, x * (1 - y), x * y)
        q = (i * len(A) + j) * ne + l
        q = q, q + ne, q + len(A) * ne, q + (len(A) + 1) * ne
        return (1 - z) * sum(b * f[c] for b, c in zip(w, q)) + z * sum(b * f[c + 1] for b, c in zip(w, q)) + np.maximum(np.abs(n) - N[-1], 0) * 30 + np.maximum(np.abs(a) - A[-1], 0) * 200

    def steer(self, s, n, a, v, now=None, h=3.0):
        k, i = np.linspace(-self.kr, self.kl, 49), self.at(s + 0.5 * h)
        n2, a2, d = self.along(float(n), float(a), k, *self.road(s, h))
        v = min(max(float(v), math.sqrt(self.E[0])), self.top)
        e = np.clip(v * v + 2 * np.array([[(self.strong - v) / self.up], [0.0], [-self.gently]]) * d, self.E[0], self.E[-1])
        cost = (2 * d * self.top / (v + np.sqrt(e)) + self.rest(self.table(s + h), n2, a2, e)).min(0)
        cost = cost + h * (GRIP_PRICE * np.maximum(np.abs(k) * v * v / self.grip - 1, 0) ** 2 + self.near(n2 + MIDDLE * np.sin(a2), i, v))
        if now is not None:
            cost = cost + self.c["change"] * (k - now) ** 2 / (self.kl * self.kr) * 0.01
        j = int(cost.argmin())
        if 0 < j < len(k) - 1:
            a0, b0, c0 = cost[j - 1], cost[j], cost[j + 1]
            w = a0 - 2 * b0 + c0
            return float(k[j] + (0.5 * (a0 - c0) / w if w > 1e-9 else 0.0) * (k[1] - k[0]))
        return float(k[j])

    def fastest(self, out):
        """The best speeds for one lap on this way: not over the grip, slower where little room is left, slowing down gently, speeding up as hard as the car can"""
        d, n, u = out[:, 4], self.n, np.linspace(math.sqrt(self.E[0]), self.top, 60)
        k = np.abs(np.convolve(np.r_[out[-1:, 2], out[:, 2], out[:1, 2]], np.ones(3) / 3, "valid"))
        v = np.array([u[int((self.top / u + GRIP_PRICE * np.maximum(k[i] * u * u / self.grip - 1, 0) ** 2 + self.near(np.full(len(u), out[i, 5]), i, u)).argmin())] for i in range(n)])
        for i in range(2 * n - 1, -1, -1):
            v[i % n] = min(v[i % n], math.sqrt(v[(i + 1) % n] ** 2 + 2 * self.gently * d[i % n]))
        for i in range(2 * n):
            v[(i + 1) % n] = min(v[(i + 1) % n], math.sqrt(v[i % n] ** 2 + 2 * (self.strong - v[i % n]) / self.up * d[i % n]))
        return v, float((2 * d / (v + np.roll(v, -1))).sum())
    def gas(self, s, v, down=0.23, push=0.8):
        """The speed to look up in the throttle table now: the planned speed there, what it takes to speed up or slow down as planned, and a correction"""
        x = s / STEP
        i, f = int(math.floor(x)) % self.n, x - math.floor(x)
        a, b = self.v[i], self.v[(i + 1) % self.n]
        goal, rise = (1 - f) * a + f * b, (b * b - a * a) / (2 * STEP)
        return min(max(goal + rise * (self.up if rise > 0 else down) + push * max(-12.0, min(12.0, goal - v)), 0.0), self.strong)
