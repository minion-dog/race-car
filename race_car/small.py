"""Small things on our road, and people. other.py finds what is as broad as a car. A small cone was "too slim" for it in every picture (printed white board, 28 Dec, 17:28: 1.1 to 1.5 cm where 1.5 were asked for),
and of a toy figure it saw two thin legs, until the car was right before it. Here they are found by what makes them different:
    a small thing      has a strong colour and is lower than our lens. Paper, ink, shadow and floor have no colour
    a person           two legs side by side with paper between them, or one slim body: upright bars that reach from the board up to the height of our lens and above. A line that points at us gets narrower the further
                       away it is, a leg does not. Between the wheels of a car its body covers the paper, between two legs nothing does
In the unrolled picture (see other.py) everything that stands is upright, and what lies flat on the board is short: that tells a cone from a red mark on the paper."""
import math

import cv2
import numpy as np

from other import AHEAD, BEAR, COLUMN, DOWN, FAR, ROW, SIDE, UP, jump, on_road, outline, without_peaks

VIVID, BRIGHT = 0.45, 0.30                                    # a strong colour: its weakest part of blue, green and red is so much smaller than its strongest one, and that one is so bright (share of the paper's light)
SMALL = 0.8, 3.4                                              # cm: a small thing is so broad. Whatever is broader the eyes for cars see (a yellow car is a coloured thing, too)
HIGH, HIGH_NEAR = 1.0, 1.3                                    # and at least so high (cm; the second number: nearer than 15 cm, where a flat mark of 5 cm looks 1.1 cm high)
TOO_HIGH = 0.25                                               # it begins lower than this share of the way from the horizon down to its foot (2.5 cm high). What is higher is no small thing
CELLS = 9                                                     # so many cells of the unrolled picture belong to it
FLAT_SHARE, FORGETS = 0.25, 0.03                              # a board that is painted in many colours: in more than this share of the last pictures (each counts so much) a flat coloured mark lay on our road. Then colour says nothing
LEG, ONE, APART = (0.2, 2.6), 0.4, (0.2, 2.4)                 # cm: a leg is so broad, one of the two at least so much; the gap between two legs
BOTH, SLIM = (1.0, 4.8), (1.1, 2.6)                           # cm: both together; one slim body
ONE_FROM = 9.0                                                # cm before the lens: nearer than that one slim body is no person. The solid line right beside our car looks like that (28 Dec, 17:28: 19 times in 80 s)
OPEN = 0.80                                                   # so much of what is seen between two legs may be covered. Between the wheels of a car nearly all is. (Further away than 30 cm nobody sees the gap: there only their breadth counts, a car is broader)
CONE = 0.15                                                   # a bar whose lower half is coloured so much, and not its upper part, is a cone before something dark
REACH = 0.88                                                  # a leg covers this share of the rows from the horizon down to its foot
EVEN = 0.55                                                   # and at 40 % of that height it is still so broad as a share of its foot; a line on the board: 0.4
SAME = 5.5                                                    # cm: the two feet are equally far away. A dash that lies before one of them makes it seem so much nearer
INSIDE = dict(object=0.3, human=-1.2)                         # cm: its foot is at least so far inside the lines of our road (minus), and more the further away it is. The solid line itself, seen from its end, looks like a leg
CLEAR = 0.45                                                  # right before the foot most of what we see is paper
STANDS = 0.33                                                  # a leg stands on the board: beside its foot there is paper up to this share of its height. A dash that touches the far edge of the board has only the floor behind it (road #1, 28 Dec, 16:40)
ROWS = np.arange(1, DOWN + 1)[:, None]


def vivid(o):
    """1 where the unrolled picture has a strong colour, from the horizon down"""
    b, g, r = cv2.split(cv2.divide(o.flat[UP:].astype(np.float32), o.paper[UP:]))
    top, low = cv2.max(cv2.max(b, g), r), cv2.min(cv2.min(b, g), r)
    return ((low < (1 - VIVID) * top) & (top > BRIGHT) & (o.odd[UP:] > 0)).astype(np.uint8)


def made(o, v, J, foot, known, kind, high=6.0):
    """The answer in the form of other.py, or None: it does not stand on our road"""
    R = v.high / (foot * ROW)
    P = np.stack([R * np.cos(BEAR[J]) + AHEAD, R * np.sin(BEAR[J])], 1)
    n = int(np.argmin(P[:, 0]))
    along, beside, inside = on_road(P, known, INSIDE[kind] - 1.2 * R * R * ROW / v.high)
    if inside.mean() < 0.5 or along[n] > min(known["known"] + 4, FAR + 8):
        return None
    return dict(outline(P, v.lens, high), sure=0.5, along=float(along[n]), beside=float(np.median(beside)), cut=0, columns=(int(J[0]), int(J[-1])), rows=[float(q) for q in foot], kind=kind, tall=high)


def paper_beside(o, a, b, foot):
    """How far up from the foot there is paper beside it (share of its height, the better one of both sides)"""
    odd, best, top, n = o.odd[UP:], 0.0, int(foot), 1 + max(int(round(0.6 / (o.view.high / (foot * ROW) * COLUMN))), 1)      # n: right beside the shoe is its shadow
    for j in ((a - n - 1, a - n), (b + n, b + n + 1)):
        if j[0] < 0 or j[1] > 2 * SIDE:
            continue
        clear = odd[1:top, j[0]:j[1] + 1].mean(1)[::-1] < 0.6                      # from the foot upwards
        gone = np.flatnonzero(~clear[:-1] & ~clear[1:]) if len(clear) > 1 else np.zeros(0, int)      # two rows without paper: there it ends
        best = max(best, (gone[0] if len(gone) else len(clear)) / top)
    return best


class Small:
    def __init__(self):
        self.why = []                                                                # only for the tests: why something is no person
        self.painted = 0.0                                                           # share of the last pictures with a flat coloured mark on our road

    def find(self, o, v, known):
        """o = Others after its find(): the unrolled picture and its masks. -> the people and the small things"""
        self.why = []
        colour = vivid(o)
        return self.people(o, v, known, colour) + self.coloured(o, v, known, colour)

    def coloured(self, o, v, known, m):
        m[:2] = 0
        if cv2.countNonZero(m) < CELLS:
            self.painted -= FORGETS * self.painted
            return []
        n, name, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), connectivity=8)
        out, flat = [], False
        for k in range(1, n):
            x, y, w, h, area = (int(q) for q in stats[k])
            foot = y + h - 1
            if area < CELLS or foot < 8 or y < TOO_HIGH * foot:
                continue
            r = v.high / (foot * ROW)
            broad, high = r * w * COLUMN, v.high * (1 - y / foot)
            if r > FAR or not SMALL[0] <= broad <= SMALL[1]:
                continue
            part = name[y:y + h, x:x + w] == k
            on = np.flatnonzero(part.any(0))
            low = y + h - 1 - np.argmax(part[::-1][:, on], 0)                        # its lowest cell in every column
            keep = low > foot - max(0.22 * foot, 2)                                  # its foot, not a corner that hangs over
            z = made(o, v, x + on[keep], np.maximum(low[keep], 8).astype(float), known, "object", high + 0.5)
            if z is None:
                continue
            if high < (HIGH_NEAR if r < 15 else HIGH) or part.mean() < 0.45:
                flat = flat or high < 0.8 and broad > 1.2
                continue
            out.append(dict(z, high=high))
        self.painted += FORGETS * (flat - self.painted)
        return out if self.painted < FLAT_SHARE else []

    def bars(self, odd, colour, high):
        """Everything slim that reaches from the horizon down to the board: first and last column, how far away, how broad (cm), the row of its foot, is there paper before it"""
        run = (np.cumsum(odd[1:], 0, dtype=np.int32) >= REACH * ROWS) & (odd[1:] > 0)        # from the horizon down to this row nearly everything is covered
        f = np.where(run.any(0), DOWN - np.argmax(run[::-1], 0), 8)
        f = np.maximum(f, 8)
        behind = without_peaks(f.astype(np.uint8), BOTH[1] + 0.4, high).astype(float)
        f = f.astype(float)
        away = high / (f * ROW)
        up = (high / (behind * ROW) - away > jump(away)) & (away < FAR)
        out = []
        for a, b in np.flatnonzero(np.diff(np.r_[0, up.astype(int), 0])).reshape(-1, 2):
            mid = float(np.sort(f[a:b])[(b - a - 1) // 2])
            on = np.flatnonzero(np.abs(f[a:b] - mid) < 0.14 * mid + 1) + a           # its foot. A dash that lies before it and points at us makes one or two columns longer
            a, b, foot = int(on[0]), int(on[-1]), int(np.median(f[on]))
            r = high / (foot * ROW)
            broad = r * (b - a + 1) * COLUMN
            if not LEG[0] <= broad <= BOTH[1]:
                self.why.append(("broad %.1f" % broad, a, b, round(r)))
                continue
            row = int(0.4 * foot)
            if odd[max(row - 1, 1):row + 2, max(a - 1, 0):b + 2].max(0).sum() < EVEN * (b - a + 1):      # a line that points at us
                self.why.append(("line", a, b, round(r)))
                continue
            lower = float(colour[foot // 2:foot + 1, a:b + 1].mean())
            if lower > CONE and float(colour[2:max(int(0.3 * foot), 4), a:b + 1].mean()) < 0.5 * lower:      # a cone before something dark
                self.why.append(("a cone", a, b, round(r)))
                continue
            before = odd[foot + 2:min(foot + 2 + max(int(0.07 * foot), 3), DOWN), a:b + 1]
            out.append(dict(a=a, b=b, r=r, broad=broad, foot=foot, clear=bool(before.size and before.mean() < CLEAR)))
        return out

    def people(self, o, v, known, colour):
        odd = o.odd[UP:]
        bars, out, used = self.bars(odd, colour, v.high), [], set()
        for i, p in enumerate(bars):
            for j in range(i + 1, len(bars)):
                q = bars[j]
                r, foot = max(p["r"], q["r"]), min(p["foot"], q["foot"])
                gap, both = (r * n * COLUMN for n in (q["a"] - p["b"] - 1, q["b"] - p["a"] + 1))
                if gap > APART[1]:
                    break
                if i in used or j in used or gap < APART[0] or not BOTH[0] <= both <= BOTH[1] or max(p["broad"], q["broad"]) > LEG[1] or max(p["broad"], q["broad"]) < ONE or abs(p["r"] - q["r"]) > SAME or not (p["clear"] or q["clear"]):
                    continue
                if both > SLIM[1] and odd[int(0.3 * foot):int(0.7 * foot) + 1, p["b"] + 1:q["a"]].mean() > OPEN:
                    self.why.append(("a car", p["a"], q["b"], round(r)))
                    continue
                z = self.person(o, v, p["a"], q["b"], foot, known, 2)
                if z is not None:
                    used |= {i, j}
                    out.append(z)
        for i, p in enumerate(bars):
            if i not in used and SLIM[0] <= p["broad"] <= SLIM[1] and p["clear"] and p["r"] > ONE_FROM and p["a"] > 3 and p["b"] < 2 * SIDE - 3:
                z = self.person(o, v, p["a"], p["b"], p["foot"], known, 1)
                if z is not None:
                    out.append(z)
        return out

    def person(self, o, v, a, b, foot, known, legs):
        J = np.arange(a, b + 1)
        foot = np.full(len(J), float(foot))
        z = made(o, v, J, foot, known, "human")
        no = "outside" if z is None else "floor" if o.board_ends(J, foot, v) else "no paper" if not o.paper_goes_on(J, foot, v) else "line before" if o.line_before(J, foot, v, known) else ""
        if no:
            self.why.append((no, a, b, round(v.high / (foot[0] * ROW))))
            return None
        z["stands"] = paper_beside(o, a, b, foot[0])
        if z["stands"] < STANDS:
            self.why.append(("the far edge of the board", a, b, round(v.high / (foot[0] * ROW))))
            return None
        return dict(z, legs=legs)