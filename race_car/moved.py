"""How far the car drove since the last picture, read from the floor right in front of it.  25 Dec 2026.

The floor in front of the car is laid out as if seen from above, turned by as much as the walls say the car turned, and shifted until it lies on the floor of
the picture before. No dash has to be recognised or counted. So the speed is known in the middle of a tight bend too, where the car loses half of it, and right
after it, when it shoots forward again.

    m = Moved()
    m.see(img, turn, dt, v)                     every picture: turn = rad since the last one (+ = left), dt = seconds, v = about how fast it should be -> cm (minus = backwards), or None: nothing to be seen"""
import math

import cv2
import numpy as np

import lane as ln

X0, X1, SIDE, CELL = 3.6, 18.0, 7.0, 0.2                                             # this piece of the floor: cm ahead of the camera, cm to each side; cells of 2 mm
ACROSS, EDGE = 5, 10                                                                 # so many cells it may also be shifted sideways; so many are left out at both sides (the turning moves them out)
NOD = 0.005                                                                          # the car nods (rad): what is further away is seen less exactly
SLOW = 6.0                                                                           # slower than this (cm/s) it may be rolling either way
WORST = 0.75                                                                         # more of the picture than this does not fit: no answer


class Moved:
    def __init__(self):
        self.nx, self.ny = int((X1 - X0) / CELL), int(2 * SIDE / CELL)
        x, y = np.meshgrid(X0 + (np.arange(self.nx) + 0.5) * CELL, SIDE - (np.arange(self.ny) + 0.5) * CELL, indexing="ij")
        self.u, self.v = (q.astype(np.float32) for q in ln.picture(x, y))
        self.there = ((self.u > 2) & (self.u < 637) & (self.v > 2) & (self.v < 357)).astype(np.float32)
        self.count = np.maximum(cv2.blur(self.there, (31, 31)), 0.05)
        self.weight = (0.0144 / (0.0144 + (x * x / ln.LENS[6] * NOD) ** 2) * self.there).astype(np.float32)
        self.old = None

    def above(self, img):
        """The floor from above: 0 = like what is around it, down to -1.5 = ink"""
        g = cv2.remap(img, self.u, self.v, cv2.INTER_LINEAR)
        g = (g if g.ndim == 2 else cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)).astype(np.float32)
        return np.clip((g - cv2.blur(g * self.there, (31, 31)) / self.count) / 40, -1.5, 1.0) * self.there

    def see(self, img, turn, dt, v):
        old, self.old = self.old, self.above(img)
        if old is None or not 0.005 < dt < 0.3:
            return None
        on = self.fit(old, self.old, turn, dt, v) if v > -SLOW else None
        back = self.fit(self.old, old, -turn, dt, -v) if v < SLOW else None          # backwards is the same with the two pictures swapped
        if on is None or back is not None and back[1] < on[1]:
            return None if back is None else -back[0]
        return on[0]

    def fit(self, old, now, turn, dt, v):
        """How far forward from the picture old to the picture now (cm), and how much of the floor does not fit"""
        c, s, a, b = math.cos(turn), math.sin(turn), ln.AHEAD + X0 + 0.5 * CELL, SIDE - 0.5 * CELL
        M = np.array([[c, -s, (b - s * a - c * b) / CELL], [s, c, (c * a - s * b - a) / CELL]], np.float32)
        old = cv2.warpAffine(old, M, (self.ny, self.nx), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        most, side = int(min((v + 28.0) * dt + 0.6, X1 - X0 - 4.0) / CELL), slice(ACROSS + EDGE, self.ny - ACROSS - EDGE)
        new, w = now[:self.nx - most, side], self.weight[:self.nx - most, side]
        ink = float((w * new * new).sum())
        if ink < 20.0:                                                               # an empty floor
            return None
        E = cv2.matchTemplate(old[:, EDGE:self.ny - EDGE], new, cv2.TM_SQDIFF, mask=np.sqrt(w)) / ink
        g, h = np.arange(E.shape[0]) * CELL, (np.arange(E.shape[1]) - ACROSS) * CELL
        i, j = np.unravel_index(int((E + 0.25 * ((g - v * dt) / (6.0 + 90.0 * dt))[:, None] ** 2 + 0.1 * (h / 0.8)[None] ** 2).argmin()), E.shape)
        if E[i, j] > WORST:
            return None
        q = E[:, j]
        return float(i + (0.5 * (q[i - 1] - q[i + 1]) / max(q[i - 1] - 2 * q[i] + q[i + 1], 1e-6) if 0 < i < len(q) - 1 else 0.0)) * CELL, float(E[i, j])