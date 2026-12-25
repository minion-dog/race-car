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
PRICE = dict(spare=0.5, bend=0.35, middle=0.004, edge=3.0, out=12.0, end_n=0.22, end_a=22.0, change=60.0)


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
            return 1 + self.c["bend"] * (k / max(self.kl, self.kr)) ** 2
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