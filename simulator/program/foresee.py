"""What will the car in front do in the next two seconds? A small neural network (foresee.npz beside this file, only numpy) looks at the last looks at that car, at the bends and the width of the road
ahead, at what it did at these places in the laps before (a table of its habits, learned live) and at how it answered when we came near. It was trained on made-up cars on random roads, never on a real one.

    f = Foresee()
    f.see(t, s, d, v, ours, road)      the other car was seen at time t: the middle of it is s cm along the road, d cm left of the middle of the road, v cm/s; ours = the same three numbers of the middle of our car
                                       road = the dict of race_driver.py (ring, k, side, v, wide, scale). Without a closed lap nothing is learned
    f.ready                            it has seen enough (about one lap of driving of the same car). Before that nobody should ask, everything stays as it was
    f.proved                           not a whole lap yet, but what it said about this very car was better than "it goes on as now", for some seconds
    f.where(then, side=0)              then = moments on the clock of see() -> place, side, doubt of the place, doubt of the side (cm; two of three times it is right within the doubt)
                                       side: 1 = if we come out to the left now, -1 = to the right, 0 = if we stay behind it
    f.blocks(side)                     (how likely it moves over to that side when we come out there, 0..1; how sure that number is, 0..1: how often it was tried)
    f.advice()                         (NOW / WAIT / STAY, cm to the better place, side, why, for the screen)
    f.new()                            another board, or another car: forget everything

It watches itself: what the net said a moment ago is compared with what came, beside two simple rules: "it does what it usually does here" (the plain habits) and "it goes on as now". Who was better with this car counts more,
and the doubts grow (or shrink) with the errors: so a car unlike those that it was taught with does less harm."""
import math
from pathlib import Path

import numpy as np

AHEAD = np.array([0.3, 0.6, 1.0, 1.5, 2.0])                    # s: for these times the net says something, between them straight lines
TIMES = np.r_[0.0, AHEAD]
LONG, WIDE, STEP = 7.0, 3.3, 2.0                               # a car (cm); cm from step to step of the planned way
CELL, OLDER = 4.0, 0.6                                         # the table of its habits: a cell every so many cm of the lap; what is one lap older counts so much
ENOUGH, EARLY_CM = 0.9, 20.0                                   # laps of its driving that have to be seen; so many cm for "early"
PROVED = 3.0, 0.9                                              # "proved": so many seconds of what it said about this car could be compared with what came, and its errors were at most this share of those of "it goes on as now"
BREAK_S, FORGET_S = 0.6, 90.0                                  # not seen for so long: the last looks do not belong together; nor does what it did before
NEAR, ASIDE = 32.0, 1.6                                        # from here on (cm between the cars, cm beside it) it may answer to us
LATER = 0.6                                                    # s: how it moved until so long after we were there
BACK = np.array([0.12, 0.25, 0.4, 0.6, 0.9, 1.3, 1.8, 0.2, 0.5, 1.0, 1.8, 0.3, 0.6])      # s back: where it was (7), how fast it was (4), how far beside us (2)
ALONG = np.array([-6.0, 0, 6, 12, 18, 25, 33, 42, 52, 64, 78, 95, 0, 12, 25, 42, 64, 95, 0, 30])      # cm ahead of it: the bends (12), our own fastest way (6), the width (2)
GRID = np.arange(0.0, 132.0, 6.0)
FADES = np.exp(-GRID / 40.0)
N_STATE, N_ACT = 90, 2
REACH_D = np.array([1.5, 2.5, 4.0, 5.0, 5.0])                  # so far (cm) the net may move the plain answer to the side, and along the road
REACH_S = np.array([4.0, 8.0, 14.0, 22.0, 30.0])
# it watches itself
CHECK, KEEPS_S, TRUSTS_S = (2, 3), 12.0, 4.0                   # these of TIMES (0.6 and 1.0 s) are compared with what came; what was found out fades away over so long; so many seconds of that are believed before the first one (s)
LOOK_AT = [q - 1 for q in CHECK]                               # the same places in AHEAD
LAPLACE, USUAL_SHARE = 0.877, (0.65, 0.85, 1.0)                # mean error / doubt if the doubt is honest; the errors of the net, of the plain habits and of "it goes on as now" as they usually are, as shares of the last one
POWER = 8.0                                                    # their weights: 1 / (error to this power)
# where to pass
STRIDE, FOLLOWS, PAST_IT, FASTER, CURVY = 6.0, 10.0, 17.0, 16.0, 5.0      # it looks at every so many cm; from so far behind it a pass begins; from nose to tail until tail to nose (cm); at least so much faster (cm/s); in bends more room is needed (cm for 1/cm)
ROOMY, ENOUGH_ROOM, BETTER, PER_CM = 1.8, 0.8, 0.6, 0.004      # so much room (cm) is fine at once; so much is needed; waiting has to bring so much more; what every cm until then costs
GROWS, LEAST = (1.0, 2.5), 0.35                                # the doubts are changed by a factor between these (never smaller: it can only compare with what our eyes believe later, and what they are always wrong by is not in that); so much (cm) the eyes and the learned road are always wrong sideways


class Foresee:
    def __init__(self, weights=None):
        self.net = None
        file = Path(weights) if weights else Path(__file__).with_name("foresee.npz")
        if file.exists():
            with np.load(file) as z:
                self.net = {k: z[k] for k in z.files}
        self.new()

    def new(self):
        self.ring, self.facts, self.key, self.map = None, None, None, None
        self.H, self.n, self.n0 = np.zeros((128, 7)), 0, 0                       # the last looks: time, place, side, speed, gap, our side - its side, our speed. n0 = the first one of this stretch
        self.habit = self.known = self.visit = None
        self.cm, self.answer = 0.0, None
        self.mean = [0.0, 0.0, 0.0, 0.0, 0.0]                                    # weight, side, its spread (squared), speed, its spread (squared): of about the last lap
        self.A, self.b = np.zeros((3, 3)), np.zeros(3)                           # how it moved in 0.6 s, explained by: we were left of it, right of it, its habit
        self.tries, self.event, self.t_near, self.t_out, self.last_fit = [[0.0] * 3, [0.0] * 3], None, None, None, -9.0      # left, right: [so often we came out, so often it came over, by so many cm]
        self.t_stand, self.stops = None, [0, 0.0]                                # since when it stands; so often it stood, so long together (s)
        self.said, self.next = np.zeros((128, 4, 3, len(CHECK))), [0] * len(CHECK)      # what the net said at every look: place, side, their doubts, for left, stay, right; the next look whose forecasts are compared
        self.usually = np.zeros((128, 2, len(CHECK)))                            # and the plain habits: place, side
        self.found = TRUSTS_S * np.array([[q, q] for q in (*USUAL_SHARE, LAPLACE, 1.0)])      # errors of the net, of the plain habits, of "as now" (in parts of the biggest one); of all together, in doubts; seconds. For the side and for the place
        self.proof = [0.0, 0.0, 0.0]                                             # errors of all three together, of "as now", seconds: only what was really seen of this car
        self.trust, self.grow = np.zeros((2, 3)), [1.0, 1.0]                     # what comes out of that: so much each of the three counts, so much bigger the doubts are
        self.weigh()

    # ---- what is seen
    @property
    def ready(self):
        """About one lap of its driving was seen: its habits are known"""
        return self.ring is not None and self.cm > ENOUGH * self.ring and self.net is not None

    @property
    def proved(self):
        return self.ring is not None and self.net is not None and self.proof[2] > PROVED[0] and self.proof[0] < PROVED[1] * self.proof[1]

    @property
    def early(self):
        """Seen for a moment: nothing is known about this car, but how cars drive on such a road in general"""
        return self.ring is not None and self.cm > EARLY_CM and self.net is not None

    def see(self, t, s, d, v, ours, road):
        S = road["ring"]
        if S is None:
            return
        if self.ring is None or abs(S - self.ring) > 2.0 or road.get("at") is not self.map:      # another board, or the lap was learned anew (then it may be another board)
            self.new()
            self.ring, self.map, m = S, road.get("at"), int(math.ceil(S / CELL))
            self.habit, self.known = [[0.0] * 5 for _ in range(m)], np.zeros((m, 5))      # weight, side, its spread (squared), speed, its spread (squared); and the same as sums over a cell and its neighbours
        if self.key is not road["side"]:
            self.learn_road(road)
        S, H, n = self.ring, self.H, self.n
        gap, rel = (s - ours[0] + S / 2) % S - S / 2 - LONG, ours[1] - d
        old = H[n - 1].tolist() if n else None
        if old is not None and t <= old[0]:
            return
        if old is not None and t - old[0] > FORGET_S:
            self.new()
            return self.see(t, s, d, v, ours, road)
        if n == len(H):
            H[:64], self.said[:64], self.usually[:64] = H[64:].copy(), self.said[64:].copy(), self.usually[64:].copy()
            self.n0, n, self.next = max(self.n0 - 64, 0), 64, [max(q - 64, 0) for q in self.next]
        on = 0.0 if old is None else (s - old[1] + S / 2) % S - S / 2
        if old is None or t - old[0] > BREAK_S or abs(on) > 40.0:
            self.finish()
            self.n0, self.event, self.t_near, self.t_out, self.t_stand, self.next = n, None, None, None, None, [n] * len(CHECK)
        else:
            self.cm += max(on, 0.0)
        H[n] = t, s, d, v, gap, rel, ours[2]
        self.n = n + 1
        if v < 4.0:
            self.t_stand = t if self.t_stand is None else self.t_stand
        elif self.t_stand is not None:
            self.stops, self.t_stand = [self.stops[0] + 1, self.stops[1] + t - self.t_stand], None
        self.put(s % S, d, v)
        self.watch(t, s, d, gap, rel)
        self.answer = None
        if self.net is not None:
            self.check(n)
            self.said[n] = self.think()[0][:, :, CHECK]
            self.usually[n] = self.plain[1][LOOK_AT], self.plain[0][LOOK_AT]

    def check(self, n):
        """What did it say about this moment? The errors beside those of "it goes on as now" """
        H = self.H
        t, s, d, _, gap, rel, _ = H[n].tolist()
        for j, i in enumerate(CHECK):
            h, k = float(TIMES[i]), self.next[j]
            while k < n and H[k, 0] + h <= t:
                a, b = H[k].tolist(), H[n - 1].tolist()
                f = (a[0] + h - b[0]) / (t - b[0])                               # the moment itself lies between the last two looks
                if f > -0.5:
                    z = H[(k + n) // 2].tolist()
                    row = 1 if gap > NEAR or z[4] > NEAR or min(abs(rel), abs(z[5])) < ASIDE or rel * z[5] < 0 else 0 if rel > 0 else 2      # what did we do in the meantime?
                    (place, side, far, wide), (there, beside) = self.said[k, :, row, j].tolist(), self.usually[k, :, j].tolist()
                    w = min(H[k + 1, 0] - a[0], 0.2) / len(CHECK)
                    fade = math.exp(-w / KEEPS_S)
                    for q, (true, *ways, doubt, least) in enumerate(((b[2] + f * (d - b[2]), side, beside, a[2], wide, 0.3), (b[1] + f * (s - b[1]), place, there, a[1] + a[3] * h, far, 1.0))):
                        e = [abs(true - z) for z in ways]
                        size = max(*e, least)                                    # every moment counts the same, however far it went
                        both = abs(true - sum(z * y for z, y in zip(ways, self.trust[q].tolist())))
                        self.found[:, q] = fade * self.found[:, q] + w * np.array([e[0] / size, e[1] / size, e[2] / size, min(both / doubt, 4.0), 1.0])
                        self.proof = [self.proof[0] + w * both / size, self.proof[1] + w * e[2] / size, self.proof[2] + 0.5 * w]
                k += 1
            self.next[j] = k
        self.weigh()

    def weigh(self):
        """Who was better counts more"""
        e = (self.found[:3] + 1e-3) ** -POWER
        self.trust = (e / e.sum(0)).T
        self.grow = [min(max(z, GROWS[0]), GROWS[1]) for z in (self.found[3] / self.found[4] / LAPLACE).tolist()]

    def learn_road(self, road):
        """The road as this file needs it, at every step of the way (2 cm): bend, left, right, our own way, our speed"""
        m, S = len(road["v"]), road["ring"]
        at = np.arange(m) * S / m
        k = np.asarray(road["k"], float)
        c = np.r_[0.0, np.cumsum(np.r_[k[-3:], k, k[:3]])]                       # smoothed over 3 cm: the bend of a learned road trembles
        k = (c[7:] - c[:-7]) / 7.0
        self.facts = np.stack([np.interp(at, np.arange(len(k)) * 0.5, k, period=S), road["wide"][0], road["wide"][1], road["side"], road["v"]], 1)
        self.key = road["side"]

    def road_at(self, s):
        """bend, left, right, our side, our speed at these places"""
        m = len(self.facts)
        x = (s % self.ring) * (m / self.ring)
        i = x.astype(int)
        f = (x - i)[:, None]
        return self.facts[i % m] * (1 - f) + self.facts[(i + 1) % m] * f

    # ---- its habits
    def put(self, s, d, v):
        """One more look at this place of the lap. A cell is counted once a lap, with the average of its looks"""
        i = int(s / CELL) % len(self.habit)
        q = self.visit
        if q is not None and q[0] != i:
            self.finish()
            q = None
        if q is None:
            self.visit = [i, 1, d, v]
        else:
            q[1], q[2], q[3] = q[1] + 1, q[2] + d, q[3] + v
        a = self.mean
        a[0] = min(a[0] + 1.0, 180.0)                                            # about a lap of looks
        z = 1.0 / a[0]
        for j, x in ((1, d), (3, v)):
            e = x - a[j]
            a[j] += z * e
            a[j + 1] += z * (e * e * (1 - z) - a[j + 1])

    def finish(self):
        q, self.visit = self.visit, None
        if q is None:
            return
        a, m = self.habit[q[0]], len(self.habit)
        w = OLDER * a[0]
        z = 1.0 / (w + 1.0)
        for j, x in ((1, q[2] / q[1]), (3, q[3] / q[1])):
            e = x - a[j]
            if a[0] == 0:
                a[j] = x
            else:
                a[j] += z * e
                a[j + 1] = (1 - z) * (a[j + 1] + z * e * e)
        a[0] = w + 1.0
        P = [(self.habit[(q[0] + i) % m], min(self.habit[(q[0] + i) % m][0], 2.0)) for i in range(-2, 3)]
        for i in range(1, 4):                                                    # a cell and a little of its two neighbours
            z = 0.2 * P[i - 1][1], P[i][1], 0.2 * P[i + 1][1]
            self.known[(q[0] + i - 2) % m] = [sum(z)] + [z[0] * P[i - 1][0][j] + z[1] * P[i][0][j] + z[2] * P[i + 1][0][j] for j in range(1, 5)]

    def table(self, s):
        """What it usually does at these places: how well known (0..1), and [side, its spread squared, speed, its spread squared]. Never seen there: what it does on the average"""
        m = len(self.known)
        x = (s % self.ring) / CELL - 0.5
        i = np.floor(x).astype(int)
        f = (x - i)[:, None]
        a = self.known[i % m] * (1 - f) + self.known[(i + 1) % m] * f
        w = a[:, 0]
        ok = w > 0.05
        return np.minimum(w / 1.2, 1.0) * ok, np.where(ok[:, None], a[:, 1:] / np.maximum(w, 0.05)[:, None], self.mean[1:])

    def usual(self, s, d, v, ahead=AHEAD):
        """The plain way: as fast as it usually is here (times how much faster or slower it is right now), beside the middle as usual, and what it is beside its habit now goes away slowly.
        -> how well known, side there, its spread, place; and how well known here, usual side, usual speed here"""
        w, q = self.table(s + GRID)
        w0, side0, speed0 = float(w[0]), float(q[0, 0]), float(q[0, 2])
        f = min(max(v / speed0, 0.5), 1.6) if w0 > 0.2 and speed0 > 5.0 else 1.0
        if v < 4.0:                                                              # it stands: nobody knows for how long
            u = np.full(len(GRID), max(v, 1.0))
        else:
            u = np.maximum(np.where(w > 0.2, q[:, 2] * (1 + (f - 1) * FADES), v), 1.0)
        T = np.zeros(len(GRID))
        T[1:] = np.cumsum(12.0 / (u[1:] + u[:-1]))
        go = np.interp(ahead, T, GRID) + np.maximum(ahead - T[-1], 0.0) * float(u[-1])
        w, q = self.table(s + go)
        off = (d - side0) * np.exp(-go / 30.0) if w0 > 0.2 else 0.0
        return w, np.where(w > 0.2, q[:, 0] + off, d), np.sqrt(q[:, 1]), s + go, (w0, side0, speed0)

    # ---- how it answers to us
    def watch(self, t, s, d, gap, rel):
        near = -0.5 * LONG < gap < NEAR
        self.t_near = (t if self.t_near is None else self.t_near) if near else None
        out = 0 if not near or abs(rel) < ASIDE else 1 if rel > 0 else -1
        if out == 0 or self.t_out is None or self.t_out[1] != out:
            self.t_out = (t, out) if out else None
        q = self.event
        if q is not None:                                                        # we came out: does it come over?
            if t - q["t"] > 0.15:
                q["most"] = max(q["most"], q["way"] * (d - q["d"] - self.shift(q["s"], s)))
            if t - q["t"] > 1.3 or not near or out == -q["way"]:
                if t - q["t"] > 0.5:
                    a = self.tries[0 if q["way"] > 0 else 1]
                    for i, x in enumerate((1.0, min(max((q["most"] - 0.4) / 0.8, 0.0), 1.0), min(q["most"], 5.0))):
                        a[i] = 0.85 * a[i] + x
                self.event = dict(way=out, t=t, d=d, s=s, most=0.0) if out == q["way"] else None      # still out there: watch on, a slow one answers later
        elif out:
            self.event = dict(way=out, t=t, d=d, s=s, most=0.0)
        if t - self.last_fit > 0.1:
            self.last_fit = t
            H = self.H[self.n0:self.n]
            if len(H) > 3 and t - H[0, 0] > LATER:
                a = H[int(np.searchsorted(H[:, 0], t - LATER))].tolist()
                if a[4] > -0.5 * LONG:
                    close = a[4] < NEAR
                    x = max(a[5], 0.0) if close else 0.0, min(a[5], 0.0) if close else 0.0, self.shift(a[1], s, a[2])
                    self.A = 0.997 * self.A + np.outer(x, x)
                    self.b = 0.997 * self.b + np.array(x) * (d - a[2])

    def shift(self, s0, s1, d=None):
        """How far to the side it usually goes between two places; d given: from this side to its usual one"""
        w, q = self.table(np.array([s0, s1]))
        if d is not None:
            return float((q[1, 0] if w[1] > 0.2 else self.mean[1]) - d)
        return float(q[1, 0] - q[0, 0]) if min(w) > 0.2 else 0.0

    # ---- the net
    def inputs(self):
        """Everything the net looks at, each number about -1 .. 1 (90 numbers without what we want to do)"""
        H = self.H[self.n0:self.n]
        t, s, d, v, gap, rel, vo = H[-1].tolist()
        t0, a, laps = float(H[0, 0]), self.mean, self.cm / self.ring
        x = np.maximum(t - BACK, t0)                                             # the looks so long ago, between two looks a straight line
        T = H[:, 0]
        if len(H) > 1:
            i = np.maximum(np.searchsorted(T, x), 1)
            f = ((x - T[i - 1]) / (T[i] - T[i - 1]))[:, None]
            B = H[i - 1] * (1 - f) + H[i] * f
        else:
            B = np.repeat(H, len(BACK), 0)
        R = self.road_at(np.concatenate([s + ALONG, s + v * AHEAD]))
        w, there, wide, place, now = self.usual(s, d, v)
        self.plain = there, place, w                                             # think() goes on from here
        A = self.A.copy()
        A[0, 0], A[1, 1], A[2, 2] = A[0, 0] + 4, A[1, 1] + 4, A[2, 2] + 2
        L, M = self.tries
        out = self.t_out[1] * min(t - self.t_out[0], 1.5) / 1.5 if self.t_out else 0.0
        q = np.concatenate([
            (d / 5, v / 40), (B[:7, 2] - d) / 2, (B[7:11, 3] - v) / 20, (min(t - t0, 2.0) / 2,),                                                     # 0, 1; 2-8; 9-12; 13
            15 * R[:12, 0], (R[12:18, 3] - d) / 5, (R[18:20, 1:3] / 3 - 7 / 3).ravel(),                                                             # 14-25; 26-31; 32-35
            (there - d) / 3, w, wide, (place - s - v * AHEAD) / 10,                                                                                 # 36-40; 41-45; 46-50; 51-55
            (now[0], (now[1] - d) / 3, (now[2] - v) / 20, (a[1] - d) / 3, math.sqrt(a[2]) / 2, (a[3] - v) / 20, math.sqrt(a[4]) / 10, laps / (laps + 1)),      # 56-63
            15 * R[20:, 0], (min(max(gap / 20, -1.0), 2.5), rel / 4, (vo - v) / 30), B[11:, 5] / 4,                                                 # 64-68; 69-71; 72-73
            (min(t - self.t_near, 2.0) / 2 if self.t_near is not None else 0.0, out), np.linalg.solve(A, self.b),                                   # 74, 75; 76-78
            (self.A[0, 0] / (self.A[0, 0] + 30), self.A[1, 1] / (self.A[1, 1] + 30), L[0] / (L[0] + 1), M[0] / (M[0] + 1), L[1] / (L[0] + 0.3), M[1] / (M[0] + 0.3), L[2] / (L[0] + 0.3) / 2, M[2] / (M[0] + 0.3) / 2),      # 79-86
            (self.event["most"] * self.event["way"] / 2 if self.event else 0.0, min(t - self.t_stand, 3.0) / 3 if self.t_stand is not None else 0.0, self.stops[1] / max(self.stops[0], 1) / 3)])                               # 87-89
        return np.minimum(np.maximum(q, -3.0), 3.0)

    def think(self):
        """One pass through the net for all three things we could do: come out left, stay behind, come out right"""
        x = self.inputs()
        s, d, v = self.H[self.n - 1, 1:4].tolist()
        X = np.zeros((3, N_STATE + N_ACT), np.float32)
        X[:, :N_STATE] = x
        X[0, N_STATE] = X[2, N_STATE + 1] = 1.0
        self.answer = self.finish_up(run(self.net, X), s, d, v, *self.plain[:2])
        return self.answer

    @staticmethod
    def finish_up(Y, s, d, v, there, place):
        """The numbers out of the net -> for left, stay, right: place, side, doubts (now, and at the five times), chance that it comes over"""
        Y, p = Y[:, :30].reshape(3, 6, 5), Y[:, 30]
        G, E = 1 / (1 + np.exp(-Y[:, [0, 3, 2, 5]])), np.tanh(Y[:, [1, 4]])
        out = np.empty((4, 3, 6))
        out[0, :, 0], out[1, :, 0], out[2, :, 0], out[3, :, 0] = s, d, 0.5, 0.4
        out[0, :, 1:] = s + v * AHEAD + G[:, 1] * (place - s - v * AHEAD) + REACH_S * E[:, 1]
        out[1, :, 1:] = d + G[:, 0] * (there - d) + REACH_D * E[:, 0]
        out[2, :, 1:], out[3, :, 1:] = 0.2 * 70.0 ** G[:, 3], 0.1 * 40.0 ** G[:, 2]
        return out, 1 / (1 + np.exp(-p))

    def where(self, then, side=0):
        """See the first lines. After 2 s it goes on as fast as at the end, and the doubts grow on"""
        q, (t, s, d, v) = (self.answer or self.think())[0][:, 1 - side], self.H[self.n - 1, :4].tolist()
        ahead, (g, h), (a, b) = np.maximum(np.asarray(then, float) - t, 0.0), self.grow, self.trust.tolist()
        late = np.maximum(ahead - AHEAD[-1], 0.0)
        S, D = b[0] * q[0] + b[2] * (s + v * TIMES), a[0] * q[1] + a[2] * d      # the three of them, as they count
        S[1:], D[1:] = S[1:] + b[1] * self.plain[1], D[1:] + a[1] * self.plain[0]
        S[0], D[0] = s, d
        return (np.interp(ahead, TIMES, S) + late * max(float(S[5] - S[4]), 0.0) / (AHEAD[-1] - AHEAD[-2]), np.interp(ahead, TIMES, D),
                h * np.interp(ahead, TIMES, q[2]) * (1 + late / AHEAD[-1]), np.sqrt((g * (np.interp(ahead, TIMES, q[3]) + 0.3 * late)) ** 2 + LEAST ** 2))

    def blocks(self, side):
        """How likely it comes over to that side (1 = left, -1 = right) when we come out there, and how sure that number is: it grows with every time we were there"""
        p, n = float((self.answer or self.think())[1][1 - side]), self.tries[0 if side > 0 else 1][0]
        return p, n / (n + 1.0) if self.ready else 0.0

    # ---- what to do
    def advice(self):
        """Is this the place to pass? It looks over the next lap: how much room there will be beside the other car (the lines, its side there, the bends, how far it comes over) as long as both are beside each other, for a pass
        that begins now and for one that begins later. -> (word, cm to the better place, side, why). NOW: there is room here, or it does not get better; WAIT: soon there is clearly more; STAY: nowhere is enough; "": nothing to say"""
        t, s, d, v, gap, rel, vo = self.H[self.n - 1].tolist() if self.n else [0.0] * 7
        if not self.ready or v < 4.0 or not -0.5 * LONG < gap < 60.0:
            return "", 0.0, 0, ""
        q = (self.answer or self.think())[0]
        go = np.arange(0.0, self.ring, STRIDE)                                   # places of the other car
        R, (w, u) = self.road_at(s + go), self.table(s + go)
        there = np.where(s + go < q[0, 1, -1], np.interp(s + go, q[0, 1], q[1, 1]), u[:, 0])      # the next two seconds: the net, after that: its habits
        over = [max(float(q[1, 0, 3] - q[1, 1, 3]), 0.0), max(float(q[1, 1, 3] - q[1, 2, 3]), 0.0)]      # so far it comes over to the left, to the right when we come out there
        away = 0.8 + WIDE + CURVY * np.minimum(np.abs(R[:, 0]), 0.12) + 0.5 * np.sqrt(u[:, 1]) * (go > 40)
        room = [R[:, 1] - there - over[0] - away, R[:, 2] + there - over[1] - away]
        speed = np.maximum(u[:, 2], 8.0)
        Z = np.cumsum(np.maximum(np.minimum(1.1 * R[:, 4], 80.0) - speed, FASTER) / speed) * STRIDE      # so many cm we gain on it until it is there
        n = len(go)
        G = np.where(go == 0, max(gap, 0.0), min(max(gap, 0.0), FOLLOWS))        # later we begin from right behind it
        a, b = np.searchsorted(Z, Z - Z[0] + G), np.searchsorted(Z, Z - Z[0] + G + PAST_IT) + 1
        many = int((b < n).sum())                                                # further on than one lap nothing is looked at
        if many < 2:
            return "", 0.0, 0, ""
        cut = np.stack([a[:many], b[:many]], 1).ravel()
        S = np.stack([np.minimum.reduceat(x, cut)[::2] for x in room])           # least room of a pass that begins there
        i = int(S[:, 0].argmax())
        here, j = float(S[i, 0]), int((S.max(0) - PER_CM * go[:many]).argmax())
        k = int(S[:, j].argmax())
        best, side = float(S[k, j]), 1 - 2 * i
        x, y = slice(a[0], b[0]), slice(a[j], b[j])
        if here >= ROOMY or here >= ENOUGH_ROOM and best < here + BETTER:
            return "NOW", 0.0, side, "PASS IN THE STRAIGHT" if np.abs(R[x, 0]).max() < 0.02 else "ROOM ON THE LEFT" if side > 0 else "ROOM ON THE RIGHT"
        tight = (R[y, 1] + R[y, 2]).min() - (R[x, 1] + R[x, 2]).min() > 1.5
        why = "TIGHT ROAD" if tight else ("BLOCKS LEFT" if side > 0 else "BLOCKS RIGHT") if over[i] > 1.0 and here + over[i] >= ENOUGH_ROOM else "BEND" if np.abs(R[x, 0]).max() > 0.03 else "IN THE WAY"
        if best >= max(ENOUGH_ROOM, here + BETTER):
            return "WAIT", float(go[j]), 1 - 2 * k, why
        return "STAY", 0.0, side, why


def run(net, X):
    """Three layers"""
    X = np.tanh(X @ net["W0"] + net["b0"])
    X = np.tanh(X @ net["W1"] + net["b1"])
    return (X @ net["W2"] + net["b2"]).astype(float)
