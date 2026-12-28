"""The fastest path round the road that the car has learned, and the steering that keeps the car on it.

The path is one smooth closed line through the lane. Its lap time is really calculated: how fast every bend can be driven, how slowly the car speeds up and
that it gets slower gently, without braking. The line is moved to where the lap time gets lower, so a longer way wins when it is faster. It stays away from
the solid lines and needs no tighter bend than this car can drive.

    r = Line(x, y, th, left, right, limits, top, grip)      the middle of the road about every 2 cm (closed), distance to the solid lines, tightest bend left and right
    for _ in r.work(8): pass                                a bit at a time (2 ms each); 8 = so many times the search goes on from the best path so far with its handles at other places
    r.time, r.X, r.Y, r.bend, r.v, r.mid                    seconds for a lap; at every step: the place, bend, speed (mid: cm that the middle of the car is left of the middle of the road)
    r.steer(i, x, y, th, now)                               the bend to drive for a car that is there (i = about at this step); it looks about 35 cm ahead"""
import math

import numpy as np

BODY, MIDDLE = 1.65, 1.9                                      # half the width of the car, from its rear axle to its middle (cm)
STRONG, UP, GENTLY = 76.0, 0.37, 60.0                         # speeding up: towards this speed (cm/s) with this time (s); getting slower: cm/s2
SPARE, NEAR = 2.3, 3.5                                        # the side of the car stays so far away from the solid line if it can, its middle always (cm)
KNOT = 7.0                                                    # the path has a handle every so many cm of road
RELAY = 7.0, 6.0, 5.0, 8.0                                    # and when the search goes on from the best path so far: at other places, every so many cm
SHARE = 0.9                                                   # so much of the tightest bend is planned, the rest is for corrections
# prices in seconds, for every cm of road
EDGE, EDGE_NEAR, EDGE_LEAST = 0.04, 0.6, 30.0                 # too near to the solid line, nearer than NEAR, nearer than it may ever come (for cm2)
TIGHT, TIGHTEST = 500.0, 5000.0                               # more than the share, more than the car can (for 1/cm2)
TURNING, ROUGH = 5.0, 2.0                                     # turning the wheels; a bend, in the first rough path
# steering
WIDER, FIT = 95.0, 1.02                                       # the faster, the less it turns: at this speed (cm/s) only half as much as when it crawls; the limits are those at 20 cm/s, and it keeps 2 % of them
OUT, AFTER = 1.2, 8.0                                         # a turn tighter than the car can: it may come out of the path by so many cm before it has to creep there; so many cm later it is back
AHEAD, BLOCK = 16, 2                                          # looks so many steps ahead, a new bend every BLOCK steps
FIRM, CALM = 8.0, 1200.0                                      # after how many cm it is back on the path, about; price of changing the bend


def turn_back(q):
    return (q + math.pi) % (2 * math.pi) - math.pi


def over(q, left, right):
    """How far q is above left or below -right"""
    return np.maximum(q - left, 0) - np.maximum(-q - right, 0)


def comes_out(k, d, left, right):
    """How many cm the car comes out of the path where that needs a tighter bend k than the car can (closed path, d = cm of every step), though it steers as far as it goes: 0 where it can follow"""
    q, m, out = np.abs(over(k, left, right)), len(k), np.zeros(len(k))
    if not q.any() or q.all():
        return out if not q.any() else np.full(m, 99.0)
    i0 = int(np.nonzero(q == 0)[0][0])
    j = np.nonzero(q[(i0 + np.arange(m)) % m])[0]
    for run in np.split(j, np.nonzero(np.diff(j) > 3)[0] + 1):                       # turns with less than 3 easy steps between them are one turn
        i = (i0 + np.arange(run[0], run[-1] + 1)) % m
        out[i] = (q[i] * d[i]).sum() * (0.5 * d[i].sum() + AFTER)
    return out


class Line:
    def __init__(self, x, y, th, left, right, limits, top, grip, strong=STRONG, up=UP, gently=GENTLY, spare=SPARE, near=NEAR, share=SHARE, knot=KNOT, firm=FIRM, calm=CALM, rounds=40, keep=((-1.0, 1.0), (1.0, 1.0)), crawl=26.0, least=0.0, **_):
        self.x, self.y, self.th = (np.asarray(q, float) for q in (x, y, th))
        self.nx, self.ny, self.m = -np.sin(self.th), np.cos(self.th), len(self.x)
        self.left, self.right = (np.broadcast_to(np.asarray(q, float), self.x.shape) for q in (left, right))
        (self.kl, self.kr), self.share, self.spare, self.closest = limits, share, spare, near
        self.top, self.grip, self.strong, self.up, self.gently, self.keep = top, grip, max(strong, top + 1), up, gently, keep      # keep: share of the speed that is left in a bend (bends, shares)
        self.crawl, self.creep = crawl, 0.0                                          # so slowly it comes to a turn that is tighter than this car can: there it has to back up
        self.rounds, self.firm, self.calm, self.hard, self.rough, self.least = rounds, firm, calm, 1.0, False, least      # least: the middle of the car never plans to come nearer to a solid line than this (cm), whatever a tighter bend costs; 0 = no such rule
        self.space = float(np.hypot(np.roll(self.x, -1) - self.x, np.roll(self.y, -1) - self.y).mean())
        self.basis(knot)
        self.z = np.zeros(self.h)

    # ---- the path
    def basis(self, knot, shift=0.0):
        """The path is a cubic B-spline with one handle every few cm; only the handles move, straight to the left or right. shift: they all sit so many steps earlier"""
        m, h = self.m, max(int(round(self.m * self.space / knot)), 8)
        u = (np.arange(m) + shift) * h / m
        i, f = np.floor(u).astype(int), u - np.floor(u)
        B, B1, B2 = np.zeros((m, h)), np.zeros((m, h)), np.zeros((m, h))
        for j, (p, q, r) in enumerate((((1 - f) ** 3 / 6, -(1 - f) ** 2 / 2, 1 - f), ((3 * f ** 3 - 6 * f ** 2 + 4) / 6, (3 * f ** 2 - 4 * f) / 2, 3 * f - 2),
                                       ((-3 * f ** 3 + 3 * f ** 2 + 3 * f + 1) / 6, (-3 * f ** 2 + 2 * f + 1) / 2, 1 - 3 * f), (f ** 3 / 6, f ** 2 / 2, f))):
            for M, z in ((B, p), (B1, q), (B2, r)):
                M[np.arange(m), (i + j - 1) % h] = z
        fit = np.linalg.solve(B.T @ B + 1e-3 * np.eye(h), B.T)
        g = np.floor(np.arange(h) * m / h - shift).astype(int) % m
        self.qx, self.qy, self.Nx, self.Ny = fit @ self.x, fit @ self.y, self.nx[g], self.ny[g]
        self.B, self.B1, self.B2, self.du, self.h = B, B1, B2, h / m, h

    def take(self, X, Y):
        """The same path with the handles that are there now"""
        A, b = np.r_[self.B * self.Nx, self.B * self.Ny], np.r_[X - self.B @ self.qx, Y - self.B @ self.qy]
        self.z = np.linalg.solve(A.T @ A + 1e-3 * np.eye(self.h), A.T @ b)

    def shape(self, z, slopes=False):
        """z = how far every handle is moved to the left -> bend, cm of path, place of the middle of the car beside the middle of the road; slopes: how they change with z"""
        qx, qy = self.qx + z * self.Nx, self.qy + z * self.Ny
        X, Y, x1, y1, x2, y2 = self.B @ qx, self.B @ qy, self.B1 @ qx, self.B1 @ qy, self.B2 @ qx, self.B2 @ qy
        s2 = x1 * x1 + y1 * y1
        s = np.sqrt(s2)
        k = (x1 * y2 - y1 * x2) / (s2 * s)
        head = np.arctan2(y1, x1)
        a = turn_back(head - self.th)
        n = (X - self.x) * self.nx + (Y - self.y) * self.ny
        if not slopes:
            self.last = X, Y, head, n
            return k, s * self.du, n + MIDDLE * np.sin(a)
        Bx, By, Cx, Cy = self.B1 * self.Nx, self.B1 * self.Ny, self.B2 * self.Nx, self.B2 * self.Ny
        along = (x1[:, None] * Bx + y1[:, None] * By) / s2[:, None]
        Jk = (Bx * y2[:, None] + x1[:, None] * Cy - By * x2[:, None] - y1[:, None] * Cx) / (s2 * s)[:, None] - 3 * k[:, None] * along
        Ja = (x1[:, None] * By - y1[:, None] * Bx) / s2[:, None]
        Jn = self.B * (self.nx[:, None] * self.Nx + self.ny[:, None] * self.Ny)
        return Jk, along * (s * self.du)[:, None], Jn + MIDDLE * np.cos(a)[:, None] * Ja

    def pace(self, k, d):
        """The fastest speeds on this path, the time of a lap, and how much time a tighter bend costs at every step"""
        m, g, top = self.m, self.grip, self.top
        if self.rough:
            return np.full(m, top), float((d * (1 / top + ROUGH * k * k)).sum()), 2 * ROUGH * k * d
        q = np.maximum(np.abs(k), g / top ** 2)
        cap, slope, K = g / q, g / q ** 2, np.where(k > 0, self.kl, self.kr)         # speed squared that the bend allows
        slip = np.maximum(WIDER ** 2 * (FIT * K / q - 1.0), self.crawl ** 2)         # and at which the wheels can still turn it so tightly
        slope = np.where(slip < cap, np.where(slip > self.crawl ** 2, WIDER ** 2 * FIT * K / q ** 2, 0.0), slope)
        cap = np.minimum(cap, slip)
        if self.creep:
            cap = np.where(self.out > OUT, np.minimum(cap, self.creep ** 2), cap)
        E, src, w, D, strong = cap.tolist(), list(range(m)), [1.0] * m, d.tolist(), (self.strong * np.interp(k, *self.keep)).tolist()
        i0, slow = int(cap.argmin()), 2 * self.gently
        for j in range(1, 2 * m):                                                    # getting slower in time: backwards round the lap, from the slowest place
            i = (i0 - j) % m
            p = (i + 1) % m
            e = E[p] + slow * D[i]
            if e < E[i]:
                E[i], src[i], w[i] = e, src[p], w[p]
        for j in range(1, 2 * m):                                                    # speeding up as hard as it can
            i = (i0 + j) % m
            p = (i - 1) % m
            v = math.sqrt(E[p])
            e = max(E[p] + 2 * (strong[p] - v) / self.up * D[p], 25.0)                # in a bend the car is much weaker
            if e < E[i]:
                E[i], src[i], w[i] = e, src[p], w[p] * max(1 - D[p] / (self.up * v), 0.0)
        E = np.array(E)
        v = np.sqrt(E)
        cost = np.zeros(m)
        np.add.at(cost, np.array(src), 0.5 * d / (E * v) * np.array(w))              # every step belongs to the bend that holds it back
        return v, float((2 * d / (v + np.roll(v, -1))).sum()), np.where(np.abs(k) > g / top ** 2, cost * slope, 0.0) * np.sign(k)

    def price(self, z):
        k, d, mid = self.shape(z)
        v, time, dk = self.pace(k, d)
        want = BODY + self.spare
        wide = (EDGE, over(mid, np.maximum(self.left - want, 0.3), np.maximum(self.right - want, 0.3))), (EDGE_NEAR, over(mid, self.left - self.closest, self.right - self.closest))
        if self.least:
            wide += (EDGE_LEAST, over(mid, np.maximum(self.left - self.least, 0.3), np.maximum(self.right - self.least, 0.3))),
        bent = (TIGHT * self.hard, over(k, self.share * self.kl, self.share * self.kr)), (TIGHTEST * self.hard, over(k, self.kl, self.kr))
        jump = np.roll(k, -1) - k
        total = time + sum(w * float((d * q ** 2).sum()) for w, q in wide + bent) + TURNING * float((jump ** 2).sum())
        return total, (k, d, mid, v, time, dk, wide, bent, jump)

    def improve(self):
        z = self.z
        best, facts = self.price(z)
        hold, eye, still = 0.1, np.eye(self.h), 0
        for _ in range(self.rounds):
            k, d, mid, v, time, dk, wide, bent, jump = facts
            Jk, Jd, Jm = self.shape(z, True)
            Jj = np.roll(Jk, -1, 0) - Jk
            grad = Jk.T @ (dk + 2 * d * sum(w * q for w, q in bent)) + Jd.T @ (1 / v) + Jm.T @ (2 * d * sum(w * q for w, q in wide)) + 2 * TURNING * Jj.T @ jump
            wk = np.abs(dk) / np.maximum(np.abs(k), 0.01) + 2 * d * sum(w * (q != 0) for w, q in bent) + 0.05
            H = (Jk.T * wk) @ Jk + (Jm.T * (2 * d * sum(w * (q != 0) for w, q in wide))) @ Jm + 2 * TURNING * Jj.T @ Jj
            for _ in range(8):
                step = np.linalg.solve(H + hold * eye, -grad)
                step *= min(1.0, 2.0 / max(np.abs(step).max(), 1e-9))
                new, f = self.price(z + step)
                if new < best:
                    break
                hold *= 8
            yield
            if new >= best:
                break
            still = still + 1 if best - new < 2e-4 * best else 0
            z, best, facts, hold = z + step, new, f, max(hold / 5, 1e-4)
            if still > 3:
                break
        self.z, self.facts, self.total = z, facts, best

    def work(self, relays=0):
        self.turns = 0
        for self.hard, self.rough in ((0.02, True), (0.02, False), (0.15, False), (1.0, False)):     # first roughly a short way with wide bends, then the time; at last the bends that are too tight are opened up
            for _ in self.improve():
                self.turns += 1
                yield
        yield from self.relay(relays)
        self.creep, self.out = self.crawl, comes_out(*self.shape(self.z)[:2], self.kl, self.kr)
        self.bend, self.d, self.mid, self.v, self.time = self.price(self.z)[1][:5]
        self.shape(self.z)
        self.X, self.Y, self.H, self.side = self.last
        self.prepare()

    def relay(self, n):
        """The search ends where no small move of the handles helps any more, and on the same road that is a better or a worse path, just by where the handles happen to sit (camel board, highest gear:
        6.5 to 7.0 s for a lap). With its handles at other places the best path so far finds ways on: after 8 times 0.4 s a lap are won, and it is nearly the same path every time"""
        names = "B", "B1", "B2", "qx", "qy", "Nx", "Ny", "du", "h", "z", "total"
        best = [getattr(self, q) for q in names]
        for i in range(n):
            self.shape(self.z)
            X, Y = self.last[:2]
            knot = RELAY[i % len(RELAY)]
            self.basis(knot, (0.618 * (i + 1)) % 1.0 * knot / self.space)            # 0.618: the places never come again
            self.take(X, Y)
            for self.hard in (0.15, 1.0) if i % 2 else (1.0,):                       # every second time first with little care for the limits: that shakes it loose
                for _ in self.improve():
                    self.turns += 1
                    yield
            if self.total < best[-1]:
                best = [getattr(self, q) for q in names]
            else:
                for q, value in zip(names, best):
                    setattr(self, q, value)

    # ---- driving it
    def prepare(self):
        """What a change of the bend now does to the place beside the path later: tables for every step, so that steer() is quick"""
        m, c = self.m, AHEAD // BLOCK
        S = np.zeros((m, 2, 2 + c))                                                  # (place, direction) as a sum of: place now, direction now, change of the bend in every block
        S[:, 0, 0] = S[:, 1, 1] = 1.0
        out = []
        for j in range(AHEAD):
            i = (np.arange(m) + j) % m
            h, k2 = self.d[i][:, None], (self.bend[i] ** 2)[:, None]
            u = -k2 * S[:, 0]
            u[:, 2 + j // BLOCK] += 1.0
            S = np.stack([S[:, 0] + h * S[:, 1] + 0.5 * h * h * u, S[:, 1] + h * u], 1)
            out.append(S)
        T = np.stack(out, 1)                                                         # [start][step][place, direction][...]
        self.T, self.extra = T[:, :, 0] + MIDDLE * T[:, :, 1], 0.0                   # the middle of the car
        G, F = self.T[:, :, 2:], self.T[:, :, :2]
        D = np.eye(c) - np.eye(c, k=-1)                                              # changes from block to block
        self.M = np.einsum("aij,aik->ajk", G, G) + (self.firm ** 4 * BLOCK * np.eye(c) + self.calm * D.T @ D)[None]
        self.Q = np.einsum("aij,aik->ajk", G, F)
        j = (np.arange(m)[:, None] + np.arange(AHEAD).reshape(c, BLOCK).mean(1).round().astype(int)[None]) % m
        self.plan = self.bend[j]                                                     # the planned bend in every block

    def near(self, i, x, y):
        """The nearest place on the path around step i: step (with a fraction), cm left of the path"""
        j = (int(i) + np.arange(-9, 10)) % self.m
        ax, ay = self.X[j], self.Y[j]
        bx, by = self.X[(j + 1) % self.m] - ax, self.Y[(j + 1) % self.m] - ay
        L = np.hypot(bx, by)
        z = np.clip(((x - ax) * bx + (y - ay) * by) / L ** 2, 0, 1)
        q = (x - ax - z * bx) ** 2 + (y - ay - z * by) ** 2
        h = int(q.argmin())
        return float(j[h] + z[h]), float(((y - ay[h]) * bx[h] - (x - ax[h]) * by[h]) / L[h])

    def off(self, i, x, y, th):
        """step on the path, cm left of it, direction against it"""
        q, side = self.near(i, x, y)
        i, f = int(q) % self.m, q - int(q)
        return q, side, turn_back(th - self.H[i] - f * turn_back(self.H[(i + 1) % self.m] - self.H[i]))

    def steer(self, i, x, y, th, now=None, aside=0.0):
        """The bend for now. aside: so many cm more to the left it is taken to be, because it came out so far there in the laps before"""
        q, side, a = self.off(i, x, y, th)
        side += aside
        i = int(round(q)) % self.m
        plan, c = self.plan[i], AHEAD // BLOCK
        g = -self.Q[i] @ np.array([max(-4.0, min(4.0, side)), max(-0.6, min(0.6, a))])
        if now is not None:                                                          # the plan's own changes of the bend are free, only what comes on top of them has to be calm
            g[0] += self.calm * self.extra
        low, high, M = -self.kr - plan, self.kl - plan, self.M[i]
        u, free = np.zeros(c), np.ones(c, bool)
        for _ in range(4):                                                           # what the car cannot turn is cut off, the rest is worked out again
            u[free] = np.linalg.solve(M[np.ix_(free, free)], g[free] - M[np.ix_(free, ~free)] @ u[~free])
            bad = free & ((u > high) | (u < low))
            if not bad.any():
                break
            u[bad] = np.clip(u, low, high)[bad]
            free &= ~bad
            if not free.any():
                break
        self.extra = float(np.clip(u[0], low[0], high[0]))
        return float(plan[0] + self.extra)
