"""CLOCKWISE or ANTICLOCKWISE under the round map: which way round the car goes, seen from above, as a word and a curved arrow.

WayHud is the usual Hud (hud.py) and draws this sign on top. It comes from the road itself and from the way the car looks on it, never from a setting. While the road is not a whole
loop yet, nothing is shown: before that nobody can know it. A car that backs up still looks the same way round, so the word stays. Only for showing: nothing here steers the car."""
import math

import cv2
import numpy as np

import hud_art as art
import ui
from hud import Hud, W, yes

X, Y, WIDE, HIGH = W - 270 + 132, 254, 226, 38                       # its middle, its top, its size: right under the round map
SURE_CM, NEAR_CM, STEP_CM = 40.0, 30.0, 8.0                          # so far the car has to go the other way before the word changes; farther from the road it says nothing new
WORDS = {-1: "CLOCKWISE", 1: "ANTICLOCKWISE"}


def even(P):
    """The loop with a point every few cm (the first one not again at the end), or None"""
    d = np.hypot(*np.diff(P, axis=0).T)
    P = P[np.r_[True, d > 0.01]]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    n = int(s[-1] / STEP_CM)
    t = np.arange(n) * s[-1] / max(n, 1)
    return np.stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], 1) if n >= 8 else None


def turns(P):
    """How often the loop turns around itself: 1 = once to the left, -1 = once to the right"""
    d = np.diff(np.vstack([P, P[:2]]), axis=0)
    a = np.arctan2(d[:, 1], d[:, 0])
    return int(round(float(((np.diff(a) + math.pi) % (2 * math.pi) - math.pi).sum()) / (2 * math.pi)))


class Way:
    """1 = anticlockwise, -1 = clockwise, 0 = not known"""

    def __init__(self):
        self.road, self.loop, self.round, self.now, self.last, self.other = None, None, 0, 0, None, 0.0

    def see(self, mid, car):
        """mid = the middle of the road as a closed line (cm, y to the left of x), car = (x, y, heading)"""
        if mid is None or car is None:
            self.now, self.last, self.other = 0, None, 0.0
            return 0
        road = len(mid), float(mid[0, 0]), float(mid[len(mid) // 2, 1]), float(mid.sum())
        if road != self.road:
            self.road, self.loop = road, even(mid)
            self.round = turns(self.loop) if self.loop is not None else 0
        went, self.last = 0.0 if self.last is None else math.hypot(car[0] - self.last[0], car[1] - self.last[1]), (car[0], car[1])
        if abs(self.round) != 1:                                     # a road that crosses itself like an 8 has no such direction
            self.now = 0
            return 0
        away = np.hypot(*(self.loop - car[:2]).T)
        k = int(np.argmin(away))
        d = self.loop[(k + 1) % len(self.loop)] - self.loop[k - 1]
        along = (d[0] * math.cos(car[2]) + d[1] * math.sin(car[2])) / max(math.hypot(*d), 1e-6)
        if away[k] > NEAR_CM or abs(along) < 0.5:                    # beside the road, or across it
            return self.now
        found = self.round if along > 0 else -self.round
        if went > SURE_CM or self.now == 0:                          # another drive or another place in it, or the first time
            self.now, self.other = found, 0.0
        elif found == self.now:
            self.other = 0.0
        else:
            self.other += went
            if self.other > SURE_CM:
                self.now, self.other = found, 0.0
        return self.now


def sign(out, way):
    """The plate with the arrow and the word"""
    x = X - WIDE // 2
    art.put(out, art.chip(WIDE, HIGH), x, Y)
    c, r = (x + 38, Y + HIGH // 2 + 3), 11
    cv2.ellipse(out, c, (r, r), 0, -10 if way > 0 else -75, 255 if way > 0 else 190, ui.CYAN, 2, cv2.LINE_AA)       # the arc is open at the top; its arrow head stands at one end or at the other
    a = math.radians(-10 if way > 0 else 190)
    p, t = np.array([c[0] + r * math.cos(a), c[1] + r * math.sin(a)]), np.array([math.sin(a), -math.cos(a)]) * way
    side = np.array([-t[1], t[0]])
    cv2.fillPoly(out, [np.round(np.array([p + 13 * t, p - 1 * t + 6 * side, p - 1 * t - 6 * side]) * 16).astype(np.int32)], ui.CYAN, cv2.LINE_AA, 4)
    art.write(out, WORDS[way], x + 62 + (WIDE - 78) // 2, Y + 25, 15, ui.WHITE, "center")


class WayHud(Hud):
    """The usual instruments and the sign"""

    def __init__(self, *args, **more):
        super().__init__(*args, **more)
        self.way = Way()

    def draw(self, picture, i):
        out = super().draw(picture, i)
        try:
            way = self.way.see(self.mid if yes(i.get("closed")) else None, self.car)
            if way:
                sign(out, way)
        except Exception as e:                                       # a mistake here must not take the instruments away
            self.mistake = e
        return out
