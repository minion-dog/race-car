"""A board on which the road splits in two, for the simulation, and a drive on it with a sign on one of the two paths.

    straight on:   the big lap. A NO ENTRY on it stands behind the place where the roads part
    turn:          the small lap, it leaves the big one in a bend and comes back to it on the other long side

Both laps share the left end of the board. The solid lines go round both roads together, so there is a gap where one road leaves the other, as somebody would draw it by hand."""
import math
from unittest import mock

import boards
import cards
import cv2
import numpy as np
import real_look
import sim

X0, X1, X2, Y0, Y1 = 16.0, 92.0, 158.0, 16.0, 88.0         # the middle lines of the two laps: from X0 to X2 the big one, to X1 the small one (cm)
ROUND, HALF = 24.0, 6.2                                    # their corners; from the middle of the road to a solid line (cm)
SAME = 3.0                                                 # nearer than this to a dash of the big lap the small one has none of its own (cm)
FINE = 10                                                  # pixels per cm when the solid lines are worked out
PATHS = "straight", "turn"


def loop(x1):
    """The middle line of one lap, clockwise, beginning at the left end of the upper long side"""
    out = []
    for x, y, begin in ((x1 - ROUND, Y1 - ROUND, 90), (x1 - ROUND, Y0 + ROUND, 0), (X0 + ROUND, Y0 + ROUND, -90), (X0 + ROUND, Y1 - ROUND, 180)):
        a = np.radians(np.linspace(begin, begin - 90, 40))
        out.append(np.stack([x + ROUND * np.cos(a), y + ROUND * np.sin(a)], 1))
    return boards.even(np.concatenate([[(X0 + ROUND, Y1)], *out]))


def clockwise(q):
    x, y = q.T
    return q if (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() < 0 else q[::-1]


def outlines(mids, size):
    """The middle of the ink of all solid lines: closed lines around both roads together, the longest one first"""
    road = np.zeros([int(q * FINE) for q in size[::-1]], np.uint8)
    for mid in mids:
        cv2.polylines(road, [np.round(mid * FINE).astype(np.int32)], True, 255, int(2 * (HALF + real_look.INK_BESIDE) * FINE))
    found = [boards.even(q[:, 0] / FINE) for q in cv2.findContours(road, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0] if len(q) > 100]
    return sorted((clockwise(boards.soft(q, 0.8)) for q in found), key=len, reverse=True)


def fork(seed=0, reverse=False):
    """The two laps as two boards for the referee of the simulation: {"straight": .., "turn": ..}. Both look the same, everything is painted on both. reverse: against the clock, then the turn goes left"""
    rng, size, mids = np.random.default_rng(seed), np.array([X2 + 16.0, Y1 + 16.0]), [loop(X2), loop(X1)]
    dash = [next(q for q in (boards.dashes(mid, rng) for _ in range(500)) if q is not None) for mid in mids]
    own = np.array([np.hypot(*(mids[0] - q[:2]).T).min() > SAME for q in dash[1]])
    dash, lines, out = np.concatenate([dash[0], dash[1][own]]), outlines(mids, size), {}
    for name, mid in zip(PATHS, mids):
        way, left = boards.frame(mid)
        made = dict(mid=mid, left=mid + HALF * left, right=mid - HALF * left, dash=dash, size=size)
        with mock.patch.object(boards, "make", lambda *_, made=made, **__: made):
            out[name] = b = sim.Board(seed, "fork", reverse=reverse)
        b.left, b.right = (boards.even(shifted) for shifted in (real_look.shifted(lines[0], -real_look.INK_BESIDE), real_look.shifted(lines[1], real_look.INK_BESIDE)))      # the painter wants the inner edges
        b.strokes = [np.concatenate([q, q[:1]]) for q in lines[2:]]
    return out


def parting(board, other):
    """The point of this lap where the other one leaves it: the last one that both have"""
    apart = np.array([np.hypot(*(other.mid - q).T).min() for q in board.mid]) > 0.4
    return int(np.flatnonzero(~apart & np.roll(apart, -1))[0])


class Drive(sim.Race):
    """The car on this board, with a sign on one of the two paths, `behind` cm behind the place where they part"""

    def __init__(self, driver, seed=1, closed=None, name="no_entry", behind=14.0, reverse=False, size=4.0, aside=0.0):
        self.both, self.things = fork(seed, reverse), []
        super().__init__(self.both["straight"], driver, seed)
        self.referee = False                               # its own referee knows one road only: see where() and off()
        further, beside, turned = self.camera.mount
        self.upright = cards.Eye((*self.camera.lens, turned), cards.AHEAD + further, beside)
        begin = parting(self.board, self.both["turn"])
        self.put(begin - int(70 / self.board.step))
        if closed:
            b = self.both[closed]
            i = (parting(b, self.both[PATHS[closed == PATHS[0]]]) + int(behind / b.step)) % b.n
            (x, y), way = b.mid[i] + aside * b.normal[i], float(b.way[i])
            self.things = [cards.sign(name, float(x), float(y), way + math.pi, size, back="phone")]

    def shot(self, x, y, *more):
        img = super().shot(x, y, *more)
        return self.upright.put(img, (x, y, more[0]), self.things)[0] if self.things else img

    def line(self):
        """Where the middle of the car was at every picture: (second, x, y)"""
        return np.array([(t, x + sim.MIDDLE * math.cos(way), y + sim.MIDDLE * math.sin(way)) for t, x, y, way, _ in self.path])

    def where(self):
        """Which paths it took, one after the other: ["turn", "turn", ..]"""
        a, b = (self.both[q].mid for q in PATHS)
        out = []
        for _, x, y in self.line():
            to_a, to_b = (np.hypot(m[:, 0] - x, m[:, 1] - y).min() for m in (a, b))
            now = PATHS[0] if to_b > 2 * HALF and to_a < HALF else PATHS[1] if to_a > 2 * HALF and to_b < HALF else ""
            if not out or out[-1] != now:
                out.append(now)
        return [q for q in out if q]

    def off(self):
        """How far the middle of the car was beside the road at most (cm), less than 0 = never"""
        return max(min(np.hypot(self.both[q].mid[:, 0] - x, self.both[q].mid[:, 1] - y).min() for q in PATHS) for _, x, y in self.line()) - HALF
