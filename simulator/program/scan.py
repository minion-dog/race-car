"""A map from above of everything the camera has seen on the last half metre of way, for the first lap. It knows no board and is empty at the start of every drive.

lane.py decides from picture to picture: what is missing in one picture is soon forgotten. Here everything stays where it was seen: the ink of the solid lines, the dashes, also at the side, and what was
looked at and is empty. The car knows how far it drove and turned since, so it knows where all that lies now. The question to this map: the road that is believed now goes somewhere else than the one of a
moment ago, which of the two fits to what was seen? A good road goes through the dashes in their usual distance, has a solid line about half a road beside it, and crosses none.
It also says when it does not know: both fit, or none of them does.

    s = Scan(); s.sits(ahead, left, seen)         where the cells of the picture from above lie (cm ahead of the rear axle, cm left), and which of them the camera sees
    s.add(gone, bent, ink, x, y)                  every picture: cm driven and rad turned since the last one, the solid ink in these cells, the dashes (cm ahead, cm left)
    s.keep(x, y), s.recall(start)                 remember a good road; where it lies now
    s.ready(half); s.judge(x, y, half, gap)       how badly does this road fit (half a road and the usual distance of the dashes in cm), and which dashes does it go through"""
import math

import numpy as np

CM = 0.5                                                      # a cell of the map (cm)
N = 512                                                       # so many cells to each side, then it begins again from the other side (256 cm)
OLD_CM = 50.0                                                 # what was not seen for so many cm of way does not count any more
TURNS = 25.0                                                  # and 1 rad turned makes everything as much older as so many cm: in a tight turn the car misjudges its turning by up to 15 %, then the things seen before it lie somewhere else
KEEP = 0.80                                                   # a cell that is seen again: so much of what was known about it still counts
SHARE = 0.30                                                  # ink in this share of the sights (the near ones count more): there is a line
SAW = 0.06                                                    # a cell that was seen worse than this is not known
FRONT, BEHIND, ASIDE = 46.0, 8.0, 40.0                        # the piece of the map around the car (cm ahead of the rear axle, behind it, to each side)
STEP = 2.0                                                    # a road is judged at a place every so many cm
DASH_CM = 1.8                                                 # it goes through a dash if it passes it no further away (cm)
ON_IT = 6.0                                                   # the car drives on the road that it remembers if a place of it is so near (cm; it begins 4 cm ahead of the car)
NEARER = 0.27                                                 # a dash that lies nearer to a solid line than this share of half a road is a piece of that line
AROUND = np.stack([q.ravel() for q in np.mgrid[-5:6, -5:6]])  # the cells around a dash
ROUND = np.hypot(*AROUND) * CM < 1.8                          # those that the dash covers


class Scan:
    def __init__(self):
        self.x, self.y, self.th, self.gone = 0.0, 0.0, 0.0, 0.0
        self.ink, self.saw, self.when = np.zeros(N * N, np.float32), np.zeros(N * N, np.float32), np.full(N * N, -1e6, np.float32)
        self.D = np.zeros((0, 6))                             # the dashes: place (x, y), weight, seen in how many pictures, from how near (cm), at which cm of way
        self.kept = None                                      # the good road: its places in the map, at which cm of way
        i, j = np.mgrid[0:int((FRONT + BEHIND) / CM), 0:int(2 * ASIDE / CM)]
        self.sx, self.sy, self.shape = (i.ravel() * CM - BEHIND).astype(np.float32), (ASIDE - j.ravel() * CM).astype(np.float32), i.shape

    def sits(self, ahead, left, seen):
        """How the camera sits"""
        self.pick = np.flatnonzero(seen)
        self.vx, self.vy = ahead.ravel()[self.pick].astype(np.float32), left.ravel()[self.pick].astype(np.float32)
        r2 = (self.vx - 3.0) ** 2 + self.vy ** 2
        self.much = (0.3 / (0.3 + 0.0022 * r2)).astype(np.float32) ** 2      # what is seen from near counts more

    def place(self, x, y):
        """Cells of the map for these places in the axes of the car"""
        c, s = np.float32(math.cos(self.th) / CM), np.float32(math.sin(self.th) / CM)
        i, j = c * x - s * y + np.float32(self.x / CM % N + N), s * x + c * y + np.float32(self.y / CM % N + N)          # always above zero: there cutting off is rounding down
        return ((i.astype(np.int32) & (N - 1)) << 9) | (j.astype(np.int32) & (N - 1))

    def add(self, gone, bent, ink, x, y):
        """One picture"""
        a = self.th + 0.5 * bent
        self.x, self.y, self.th, self.gone = self.x + gone * math.cos(a), self.y + gone * math.sin(a), self.th + bent, self.gone + abs(gone) + TURNS * abs(bent)
        q = self.place(self.vx, self.vy)
        old = KEEP * (self.gone - self.when[q] < OLD_CM)
        self.saw[q] = self.saw[q] * old + self.much
        self.ink[q] = self.ink[q] * old + self.much * (ink.ravel()[self.pick] > 0)
        self.when[q] = self.gone
        self.dashes(np.asarray(x, float), np.asarray(y, float))

    def dashes(self, x, y):
        """The dashes of one picture: each one is one that is known already, or a new one"""
        r = np.hypot(x - 3.0, y)
        ok = np.isfinite(r) & (r < 45.0)
        x, y, r = x[ok], y[ok], r[ok]
        c, s = math.cos(self.th), math.sin(self.th)
        X, Y, g = self.x + c * x - s * y, self.y + s * x + c * y, 1.0 / (0.3 + 0.0022 * r * r) ** 2
        D = self.D = self.D[self.gone - self.D[:, 5] < OLD_CM]
        new = np.ones(len(x), bool)
        if len(D) and len(x):
            d = np.hypot(X[:, None] - D[:, 0], Y[:, None] - D[:, 1])
            i, k = d.argmin(1), np.arange(len(x))
            same = (d.argmin(0)[i] == k) & (d[k, i] < np.minimum(0.9 + 0.055 * r, 2.4))
            i, k = i[same], k[same]
            w = np.minimum(D[i, 2], 3.0 * g[k])               # the newest sights count most: they are the nearest, and the way since then is the shortest
            D[i, 0], D[i, 1] = (D[i, 0] * w + X[k] * g[k]) / (w + g[k]), (D[i, 1] * w + Y[k] * g[k]) / (w + g[k])
            D[i, 2], D[i, 3], D[i, 4], D[i, 5] = w + g[k], D[i, 3] + 1, np.minimum(D[i, 4], r[k]), self.gone
            new[k] = False
            new &= d.min(1) > 1.5
        if new.any():
            self.D = np.vstack([D, np.stack([X[new], Y[new], g[new], np.ones(new.sum()), r[new], np.full(new.sum(), self.gone)], 1)])

    def keep(self, x, y):
        """This road (a place every STEP cm, axes of the car) is a good one: where it lies in the map"""
        c, s = math.cos(self.th), math.sin(self.th)
        self.kept = self.x + c * x - s * y, self.y + s * x + c * y, self.gone

    def recall(self, start):
        """The good road of a moment ago in the axes of the car now, from so many cm ahead on; None = there is none, it is used up, or the car does not drive on it any more"""
        if self.kept is None or self.gone - self.kept[2] > OLD_CM:
            return None
        c, s, dx, dy = math.cos(self.th), math.sin(self.th), self.kept[0] - self.x, self.kept[1] - self.y
        x, y = c * dx + s * dy, -s * dx + c * dy
        r = np.hypot(x, y)
        i = int(r.argmin())
        if r[i] > ON_IT:
            return None
        while i < len(x) and (r[i] < start or x[i] < 0.0):
            i += 1
        return (x[i:], y[i:]) if len(x) - i > 4 else None

    def ready(self, half):
        """The map around the car as it stands now, for judge(): the cells of the solid lines, how well each cell was seen, the nearest dash"""
        q = self.place(self.sx, self.sy)
        saw = np.where(self.gone - self.when[q] < OLD_CM, self.saw[q], 0.0)
        line, self.known = ((self.ink[q] > SHARE * saw) & (saw > SAW)).reshape(self.shape), saw
        x, y, D = self.own()
        real = (D[:, 3] >= 3) & (D[:, 4] < 20.0)              # far away the dashes run together and look like a solid line. Where dashes were seen from near there is none
        if real.any():
            i, j, ok = self.spot(x[real], y[real], AROUND[:, ROUND])
            line[i[ok], j[ok]] = False
        self.line = np.argwhere(line)
        x, y, sure = self.pieces(half)
        self.near = self.nearest(x, y)
        self.dx, self.dy, self.sure = np.r_[x, 99.0], np.r_[y, 99.0], np.r_[sure, 0.0]

    def beside(self, x, y):
        """How many cm away from each of these places the nearest solid line is, at most 20"""
        if not len(self.line):
            return np.full(len(x), 20.0)
        q = self.cells(x, y)
        i, j = (q // self.shape[1])[:, None] - self.line[:, 0], (q % self.shape[1])[:, None] - self.line[:, 1]
        return np.minimum(np.sqrt((i * i + j * j).min(1)) * CM, 20.0)

    def own(self):
        """The dashes around the car in its axes: cm ahead, cm left, the rows of D"""
        D = self.D
        c, s = math.cos(self.th), math.sin(self.th)
        dx, dy = D[:, 0] - self.x, D[:, 1] - self.y
        x, y = c * dx + s * dy, -s * dx + c * dy
        ok = (x > -BEHIND) & (x < FRONT) & (np.abs(y) < ASIDE)
        return x[ok], y[ok], D[ok]

    def spot(self, x, y, around):
        """The cells (row, column, are they on the map around the car) around each of these places"""
        i, j = np.rint((x + BEHIND) / CM).astype(int)[:, None] + around[0], np.rint((ASIDE - y) / CM).astype(int)[:, None] + around[1]
        return i, j, (i >= 0) & (i < self.shape[0]) & (j >= 0) & (j < self.shape[1])

    def cells(self, x, y):
        i, j = ((x + BEHIND) / CM + 0.5).astype(int), ((ASIDE - y) / CM + 0.5).astype(int)
        return np.clip(i, 0, self.shape[0] - 1) * self.shape[1] + np.clip(j, 0, self.shape[1] - 1)

    def pieces(self, half):
        """The dashes, without those that are none: a real one has the solid lines half a road away. One that lies much nearer to a line belongs to it (a solid line far away, or seen at a flat angle, falls into
        pieces). It closes the hole in that line, and the next piece lies near to that one"""
        x, y, D = self.own()
        sure = np.minimum(D[:, 3] / 3.0, 1.0) * np.interp(D[:, 4], [18.0, 36.0], [1.0, 0.5])
        left = np.ones(len(x), bool)
        for _ in range(4):
            d = self.beside(x, y)
            part = left & (d < NEARER * half)
            if not part.any():
                break
            left &= ~part
            line = [self.line]
            for a, b, far in zip(x[part], y[part], d[part]):
                if far > 1.0:
                    i, j = (a + BEHIND) / CM, (ASIDE - b) / CM
                    k = self.line[((self.line[:, 0] - i) ** 2 + (self.line[:, 1] - j) ** 2).argmin()]
                    w = np.linspace(0.0, 1.0, int(np.abs(k - (i, j)).max()) + 2)[:, None]
                    line.append(np.rint((1.0 - w) * (i, j) + w * k).astype(int))
            self.line = np.vstack(line)
        return x[left], y[left], sure[left]

    def nearest(self, x, y):
        """For every cell around the car: the number of the nearest dash within 2.2 cm, -1 = none"""
        near = np.full(self.shape[0] * self.shape[1], -1)
        if len(x):
            i, j, ok = self.spot(x, y, AROUND)
            d = np.hypot(i * CM - BEHIND - x[:, None], ASIDE - j * CM - y[:, None])
            k = np.nonzero(((d < 2.2) & ok).ravel())[0]
            k = k[np.argsort(-d.ravel()[k])]                  # the nearest one is written last
            near[(i * self.shape[1] + j).ravel()[k]] = np.repeat(np.arange(len(x)), AROUND.shape[1])[k]
        return near

    def judge(self, x, y, half, gap):
        """How badly a road (a place every STEP cm) fits to the map: below 0 it fits, above 0 it does not. And the dashes that it goes through: cm along it, cm ahead, cm left. After ready()"""
        hx, hy = np.diff(x), np.diff(y)
        n = np.hypot(hx, hy) + 1e-6
        ch, sh = hx / n, hy / n
        q, id = self.cells(x[1:], y[1:]), self.near[self.cells(0.5 * (x[1:] + x[:-1]), 0.5 * (y[1:] + y[:-1]))]
        d, saw = self.beside(x[1:], y[1:]), self.known[q]
        u, v = self.dx[id] - x[1:], self.dy[id] - y[1:]
        along, side = u * ch + v * sh, np.abs(v * ch - u * sh)
        got = np.where((along > -STEP) & (along <= 0.0) & (side < DASH_CM), self.sure[id] * (1.0 - 0.6 * (side / DASH_CM) ** 2), 0.0)
        bend = np.diff(np.unwrap(np.arctan2(sh, ch))) / STEP
        cost = float((25.0 * bend * bend).sum() + 6.0 * np.abs(np.diff(bend)).sum())                          # tight bends, and kinks
        cost += float((0.20 * np.maximum(half - 1.7 - d, 0.0) ** 2 - 0.35 * (np.abs(d - half) < 1.7) + 0.15 * (d > half + 1.7) + 0.25 * (saw < SAW) + 4.0 * (d < 1.0)).sum())      # too near to a line; a line where it should be; none; nothing seen here yet; on a line
        s = 0.5 * gap
        for g, w in zip(got.tolist(), saw.tolist()):
            s += STEP
            if g > 0.0:                                       # a dash, best in the usual distance from the last one
                cost += g * (-3.0 + 3.0 * min(abs(s / gap - 1.0), 1.2))
                s = 0.0
            elif s > 1.5 * gap and w > 0.25:                  # there should be one here, and the place was well seen
                cost += 0.25
        k = np.nonzero(got > 0.0)[0]
        return cost, np.stack([STEP * (k + 1.0), self.dx[id[k]], self.dy[id[k]]], 1)
