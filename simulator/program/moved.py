"""How far the car drove since the last picture, read from the floor in front of it.  25 Dec 2026.

The floor in front of the car is laid out as if seen from above, turned by as much as the walls say the car turned, and shifted until it lies on the floor of
the picture before. No dash has to be recognised or counted. So the speed is known in the middle of a tight bend too, where the car loses half of it, and right
after it, when it shoots forward again.
Every shift that this car can drive is tried (0 .. 95 cm/s, and down to -45 when it may be rolling backwards), and how well each of them fits says how sure the answer is: one sharp best place = sure; a flat curve (little ink), or two places
that fit equally well (dashes look alike) = unsure.

    m = Moved()
    m.see(img, turn, dt, v, back, hidden)       every picture: turn = rad since the last one (+ = left), dt = seconds, v = about how fast it should be (cm/s), back = it may be rolling backwards,
                                                hidden = boxes (x0, y0, x1, y1) of other cars in the picture: they move too, the floor there says nothing
                                                -> Way: cm (a number, minus = backwards), .err = how unsure it is (cm); or None: the floor does not say it"""
import math

import cv2
import numpy as np

import lane as ln

X0, X1, SIDE, CELL = 3.4, 25.0, 9.0, 0.2                                             # this piece of the floor: cm ahead of the camera, cm to each side; cells of 2 mm
ACROSS, EDGE, BACK = 4, 9, 2                                                         # so many cells it may also be shifted sideways; so many are left out at both sides (the turning moves them out); so many it may seem to go back (nodding)
NOD = 0.005                                                                          # the car nods (rad): what is further away is seen less exactly
FAST, REVERSE = 95.0, 45.0                                                           # nothing is faster (cm/s), forwards and backwards
FREE, NOISE = 10.0, 8.0                                                              # how much a misfit says: so many independent places in the picture (half of them); a misfit that is always there
WISH, WISH_MOST = 3.0, 14.0                                                           # between places that fit about equally well the one near the expected speed (cm/s) is taken, but a clear picture wins
SLIP = 0.2                                                                           # sideways the car does not move (cm)
FLAT = 0.2                                                                           # as good as flat: the picture does not say which of these places is right (no dash in it, or smeared at full speed), then the expected one stays
LEAST, WORST = 6.0, 1.3                                                              # less ink than this: an empty floor; less sure than this (cm): no answer
ROUND, ROUND_OLD = 8, 1.0                                                            # so much around another car is left out too: pixels in this picture; cm around the place where it was in the last one


class Way(float):
    """cm driven since the last picture, and .err = how unsure that is (cm)"""
    def __new__(cls, cm, err):
        q = super().__new__(cls, cm)
        q.err = err
        return q

    def __reduce__(self):                                                            # stored and copied as a plain number
        return float, (float(self),)


class Moved:
    def __init__(self):
        self.nx, self.ny = int(round((X1 - X0) / CELL)), int(round(2 * SIDE / CELL))
        x, y = np.meshgrid(X0 + (np.arange(self.nx) + 0.5) * CELL, SIDE - (np.arange(self.ny) + 0.5) * CELL, indexing="ij")
        self.u, self.v = (q.astype(np.float32) for q in ln.picture(x, y))
        self.there = ((self.u > 2) & (self.u < 637) & (self.v > 2) & (self.v < 357)).astype(np.float32)
        self.count = np.maximum(cv2.blur(self.there, (31, 31)), 0.05)
        self.weight = (0.0144 / (0.0144 + (x * x / ln.LENS[6] * NOD) ** 2) * self.there).astype(np.float32)
        self.old = self.covered = None

    def look(self, img):
        g = cv2.remap(img, self.u, self.v, cv2.INTER_LINEAR)
        return g if g.ndim == 2 else cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)

    def above(self, img):
        """The floor from above: 0 = like what is around it or brighter, down to -1.5 = ink. The light of the lamps lies on the paper but drives along with the car: it counts for nothing"""
        g = self.look(img).astype(np.float32)
        return np.clip((g - cv2.blur(g * self.there, (31, 31)) / self.count) / 40, -1.5, 0.0) * self.there

    def see(self, img, turn, dt, v, back=False, hidden=()):
        old, self.old = self.old, self.above(img)
        was, self.covered = self.covered, self.cover(hidden) if hidden else None
        if old is None or not 0.005 < dt < 0.3:
            return None
        return self.fit(old, self.old, turn, dt, v, max(BACK, int(min(REVERSE * dt + 0.4, 4.0) / CELL)) if back else BACK, self.free(was, self.covered, v * dt))

    def cover(self, boxes):
        """The cells of the floor that other cars hide in this picture"""
        q = np.zeros_like(self.there, np.uint8)
        for x0, y0, x1, y1 in boxes:
            q |= ((self.u > x0 - ROUND) & (self.u < x1 + ROUND) & (self.v > y0 - ROUND) & (self.v < y1 + ROUND)).astype(np.uint8)
        return q

    @staticmethod
    def free(was, covered, cm):
        """1 = nobody hid this piece of the floor, not now and not in the last picture (since then it came cm nearer), 0 = left out. None: no other car"""
        if was is None and covered is None:
            return None
        q = np.zeros_like(covered if was is None else was) if covered is None else covered
        if was is not None:
            r = int(ROUND_OLD / CELL)
            q = q | cv2.dilate(cv2.warpAffine(was, np.array([[1, 0, 0], [0, 1, -cm / CELL]], np.float32), was.shape[::-1]), np.ones((2 * r + 1, 2 * r + 1), np.uint8))
        return 1.0 - q.astype(np.float32)

    def curve(self, old, now, turn, dt, less=BACK, free=None):
        """How badly the picture now fits on the picture old for every way (from less cells backwards on): log of its chance, 0 = the best"""
        c, s, a, b = math.cos(turn), math.sin(turn), ln.AHEAD + X0 + 0.5 * CELL, SIDE - 0.5 * CELL
        M = np.array([[c, -s, (b - s * a - c * b) / CELL], [s, c, (c * a - s * b - a) / CELL]], np.float32)
        old, there = (cv2.warpAffine(q, M, (self.ny, self.nx), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) for q in (old, self.there))
        most, side = int(min(FAST * dt + 0.8, 10.0) / CELL), slice(ACROSS + EDGE, self.ny - ACROSS - EDGE)
        new, w = now[less:self.nx - most, side], self.weight[less:self.nx - most, side] * there[less:self.nx - most, side]
        if free is not None:
            w = w * free[less:self.nx - most, side]
        ink = float((w * new * new).sum())
        if ink < LEAST:
            return None
        E = np.maximum(cv2.matchTemplate(old[:, EDGE:self.ny - EDGE], new, cv2.TM_SQDIFF, mask=np.sqrt(w)), 0.0)
        q = (FREE * np.log(E + NOISE) + 0.5 * ((np.arange(2 * ACROSS + 1) - ACROSS) * CELL / SLIP)[None] ** 2).min(1)
        return q - q.min()

    def fit(self, old, now, turn, dt, v, less=BACK, free=None):
        q = self.curve(old, now, turn, dt, less, free)
        if q is None:
            return None
        g = (np.arange(len(q)) - less) * CELL
        i = int((q + np.minimum(0.5 * ((g - v * dt) / (0.25 + WISH * dt)) ** 2, WISH_MOST)).argmin())
        while 0 < i < len(q) - 1 and min(q[i - 1], q[i + 1]) < q[i] - FLAT:          # the wish only chooses the valley, not the place in it
            i += 1 if q[i + 1] < q[i - 1] else -1
        p = np.exp(-np.minimum(q, 12.0))
        cm = g[i] + (0.5 * (q[i - 1] - q[i + 1]) / max(q[i - 1] - 2 * q[i] + q[i + 1], 1e-3) * CELL if 0 < i < len(q) - 1 else 0.0)
        err = math.sqrt(float((p * (g - cm) ** 2).sum() / p.sum()))
        return None if err > WORST or i == len(q) - 1 else Way(cm if less > BACK else max(cm, 0.0), err)
