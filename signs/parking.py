"""A place to park: two cars stand side by side. Is there room for one more between them? Then our car drives in slowly and stands there. If not, it says why and drives on.

    p = Parking()
    p.look(eyes, img, t, pose, card)       every picture while the sign P is near: where do two things stand side by side? pose = our rear axle: x, y (cm), heading (rad)
    p.decide(t, driver)                    after every look: what now?
    p.command(t, driver)                   steering byte, throttle byte and word, while it parks by itself (p.drives)

1. The eyes are those of the race program for another car (other.py): what stands covers the paper in its direction from its foot up to the horizon, what is painted on the floor does not.
   Here half a centimetre counts, so it looks in finer steps, and between two rows of the picture.
2. Of both cars it wants the side that is nearer to us, with its two corners. The four corners are remembered on the floor. Every look makes them more exact, and a look from near counts more.
   They say how wide the space is, where its middle is, and in which direction it goes.
3. It stands before it, measures, and drives the whole way in its head first. Does it come too near to a car? Then it looks for the shortest way back from where it fits, straight or with the wheels turned. Too narrow: NO PARKING.
4. The last 10 cm it cannot see the corners any more. There it drives by what it knows of its own drive."""
import math

import cv2
import numpy as np
import other
from lane import BEND, GAS_LATER, LAG, LENS, WHEEL
from race_driver import AHEAD, BACK_GAS, BACK_HOLD, BACK_V, FULL, Throttle

from cards import pixel

FINE, SIDE = math.radians(0.25), 216                       # it looks into directions so far apart (rad), so many to each side: 54 degrees
FAR, NEAR = 62.0, 6.5                                      # and at things so far away from the lens (cm). Nearer the foot of a thing is below the picture
SLIM, BROAD, APART, DEEP = 1.8, 11.0, (2.0, 13.0), 4.5     # a car is at least and at most so broad (cm); two cars side by side have so much space between them, and one stands at most so much further away than the other one
HIGH = 0.5                                                 # a thing covers at least so much of what lies between its foot and the horizon
FACE = 1.3                                                 # what is at most so much further away than the nearest point of a car is the side that it shows to us (cm)
PHONE, NEAR_IT = 5.3, 32.0                                 # half of the phone that shows the sign, and a bit (cm); the space is at most so far away from the sign (cm): two shoes somewhere else are no cars
SIDE_CM = 2.2                                              # and this side is broader than this
BEHIND = 7.0                                               # something else that we see through the space is so far behind it (cm)
WIDE, NOSE, TAIL = 3.3, 5.4, 1.6                           # our car (cm): from the rear axle to its nose and to its tail
BODY = [(x, y) for x in (NOSE, 3.0, 0.5, -TAIL) for y in (WIDE / 2, -WIDE / 2)]
ROOM = 1.2                                                 # so much has to be free on each side (cm), else it is no place for us
STAND, STANDS_S, LOOKS = 46.0, 0.8, 8                      # the rear axle stands so far before the space to measure it (cm), so long (s), and with so many looks
CLOSER, TIGHT = 27.0, 0.6                                  # from far everything seems smaller if the camera is tilted a bit: it says "too narrow" only from so near (cm); and on the way in it stops when less than this is free on each side (cm)
FEW, FACES = 4, 0.2                                        # with fewer looks than this it does not see both cars from here: then it goes back until it faces the space (rad), or comes closer if it does that already
ALIKE = 0.8, 0.25                                          # the same space may seem to be so much wider or narrower (cm, and share)
AGREE, OTHER_ONE = 3, 5                                    # so many looks before it believes that there are two cars; so many that do not fit to the place we know, and it is another one (or we have driven differently than we thought)
DRIFT, CORNER, DRIFT_TURN, BACKWARDS = 0.1, 0.12, 0.006, 6.0          # so unsure is our own drive: cm (all corners together, and each one by itself) and rad for every cm, so that the looks from near count most (from far a camera that is tilted by 0.01 rad more than we think makes 6 cm); and backwards so many times more: how fast it rolls backwards it hardly knows
SAME_LOOK = 6.0                                            # looks from the same place all have the same mistake: there one counts so much less
IN_V, IN_DEEP = 20.0, 1.6                                  # so fast it drives in (cm/s); the rear axle ends so far behind the line of their near sides (cm): then all three cars are side by side
BEFORE_IT = 1.5                                            # so much stays free before our nose if the sign itself stands behind the space (cm)
ALIGN, AIM = 8.5, 9.0                                      # so far before that line it is straight before the space (cm); and from there on it steers to a point so far ahead of it on the middle line
GOOD, TOUCH, TURN_BACK = 0.55, 0.35, 0.1                   # the way in its head is good if so much of the space at our sides stays free at the narrowest place; if there is no good one it needs so much (cm); and on the way in it stops and measures again when less is left (cm)
BACK_MOST, SWING = 33.0, 0.75                              # so far it goes back at most to come in better (cm); and its plans turn the wheels only so far (1 = to the stop): there is some reserve
TRIES, LONGEST_S, SAYS_S, GONE_S = 4, 45.0, 4.0, 1.5       # so often at most; longer than this it does not try (s); so long the answer NO PARKING stays on the screen; two cars that closed the road are gone when it has not seen them for so long
STILL = 3.0                                                # slower than this it stands (cm/s)


class Eye:
    """The picture unrolled in fine steps: a column is a direction, a row a height of the line of sight, as other.View"""

    def __init__(self, lens):
        self.lens, high = tuple(lens), lens[6]
        self.ways = (SIDE - np.arange(2 * SIDE + 1)) * FINE                                # + = left
        rows = (np.arange(other.UP + other.DOWN + 1) - other.UP) * other.ROW
        away = np.where(rows > 0, high / np.maximum(rows, 1e-6), 1000.0)
        up = np.where(rows > 0, 0.0, high - rows * 1000.0)
        u, v = pixel(lens, away[:, None] * np.cos(self.ways), away[:, None] * np.sin(self.ways), np.broadcast_to(up[:, None], (len(rows), len(self.ways))))
        u, v = np.nan_to_num(u, nan=-99.0), np.nan_to_num(v, nan=-99.0)
        self.seen = ((u >= 0) & (u <= 639) & (v >= 0) & (v <= 359)).astype(np.uint8)
        self.maps = cv2.convertMaps(u.astype(np.float32), v.astype(np.float32), cv2.CV_16SC2)
        self.paper = np.clip(np.round(other.SIDE - self.ways / other.COLUMN).astype(int), 0, 2 * other.SIDE)      # the same direction in the unrolled picture of the race program
        self.high = high

    def feet(self, img, paper):
        """For every direction: how far away from the lens something stands (cm), inf = nothing. paper = how bright the empty paper would be, as the race program found it"""
        flat, paper = cv2.remap(img, self.maps[0], self.maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), paper[:, self.paper]
        dark = cv2.bitwise_not(cv2.inRange(flat, cv2.convertScaleAbs(paper, alpha=other.DARK), np.full_like(flat, 255))) & self.seen
        odd = cv2.bitwise_not(cv2.inRange(flat, cv2.convertScaleAbs(paper, alpha=other.ODD[0]), cv2.convertScaleAbs(paper, alpha=other.ODD[1]))) & self.seen
        end, before = other.columns(dark)
        foot = (dark[other.UP:] > 0) & (end - before[other.FOOT[0]] >= other.FOOT[1])
        end, before = other.columns(odd)
        covers = np.cumsum(odd[other.UP:] > 0, 0) >= HIGH * np.arange(1, other.DOWN + 2)[:, None]        # the shadow beside a car is dark too, but over it one sees the paper again
        tall = foot & (end - before[other.FULL[0]] >= other.FULL[1]) & covers
        tall[:int(self.high / (FAR * other.ROW))] = False
        q = np.where(tall.any(0), other.DOWN - np.argmax(tall[::-1], 0), 0)
        q = self.without_lines(q)
        c, row = np.arange(len(q)), np.minimum(q + other.UP, other.UP + other.DOWN - 1)
        a, b = ((flat[k, c] / np.maximum(paper[k, c], 1.0)).min(1) for k in (row, row + 1))          # the edge lies between two rows: where the light has fallen to the limit
        more = np.where(b > a + 0.02, np.clip((other.DARK - a) / np.maximum(b - a, 0.02), 0.0, 1.0), 0.0)
        return np.where(q > 0, self.high / (np.maximum(q + more, 1) * other.ROW), np.inf)

    def without_lines(self, q):
        """A line that points at us joins with the thing behind it: a narrow peak. There its neighbours count"""
        away = self.high / (np.maximum(q, 6) * other.ROW)
        out = q.copy()
        for i in np.flatnonzero(q > 0):
            n = int(0.65 / (away[i] * FINE)) + 1                                                    # 1.3 cm, half of it to each side
            a, b = q[max(i - n, 0)], q[min(i + n, len(q) - 1)]
            out[i] = min(q[i], max(a, b) + 2) if max(a, b) > 0 else 0
        return out


def things(ways, away):
    """What stands there, from left to right: [(first column, last column)]. There the paper ends much earlier than on both sides (so the edge of the board is nothing), and in one thing the distance does not jump"""
    rows = np.where(np.isfinite(away), LENS[6] / (np.minimum(away, 999.0) * other.ROW), 0.0)
    behind = LENS[6] / (np.maximum(without_peaks(rows, BROAD), 0.5) * other.ROW)
    out, last = [], None
    for i in np.flatnonzero((away < FAR) & (behind - away > np.maximum(2.0, 2.2 * np.minimum(away, 99.0) ** 2 * other.ROW / LENS[6]))):
        if last is not None and i - last <= 2 and abs(away[i] - away[last]) < max(4.5, 3.2 * away[i] ** 2 * other.ROW / LENS[6]):
            out[-1][1] = i
        else:
            out.append([i, i])
        last = i
    return [(a, b) for a, b in out if away[a:b + 1].min() * (b - a + 1) * FINE > SLIM]


def without_peaks(rows, wide):
    """The profile without everything that is narrower than so many cm there: the largest value that a window of this width reaches around every column with all of its columns"""
    n = len(rows)
    out = np.zeros(n)
    for k in sorted({int(q) for q in np.geomspace(9, n / 2, 14)}):                                   # windows of so many columns; each one is right for one distance
        reach = wide / (k * FINE)                                                                    # that far away it is as wide as asked for (cm)
        row = LENS[6] / (reach * other.ROW)
        pad = np.pad(rows, k, mode="edge")
        low = np.lib.stride_tricks.sliding_window_view(pad, k).min(1)
        full = np.lib.stride_tricks.sliding_window_view(low, k).max(1)[1:n + 1]
        out = np.maximum(out, np.minimum(full, row))                                                 # what is nearer than that is wider in the picture: a bigger window decides
    return out


def side_by_side(ways, away, card=None, known=None):
    """The two cars that stand side by side and are nearest to us, or nearest to the place that we know (its middle, its width): (points of the left one, points of the right one) as seen from the lens, or None. card = where the sign itself stands (it is no car)"""
    P = np.stack([np.where(np.isfinite(away), away, 999.0) * np.cos(ways), np.where(np.isfinite(away), away, 999.0) * np.sin(ways)], 1)
    found = [(a, b, P[a + int(np.argmin(away[a:b + 1]))]) for a, b in things(ways, away)]
    if card is not None:                                                                             # the phone with the sign is no car. (It is not taken out of the picture: then the edge of the board behind it looks like two things)
        far, way = math.hypot(*card), math.atan2(card[1], card[0])
        found = [q for q in found if abs((ways[q[0]] + ways[q[1]]) / 2 - way) > math.atan2(PHONE / 2, far) or not -0.2 * far - 2 < away[q[0]:q[1] + 1].min() - far < 0.2 * far + 2]
    best = None
    for i, (a, b, p) in enumerate(found):
        for k in range(i + 1, len(found)):
            c, d, q = found[k]
            near = max(away[a:b + 1].min(), away[c:d + 1].min())
            if any(away[e:f + 1].min() < near + BEHIND for e, f, _ in found[i + 1:k]):
                break                                                                                # something stands between them
            free = math.hypot(*(edge(ways, away, a, b, 1) - edge(ways, away, c, d, -1)))
            if not APART[0] < free < APART[1] or abs(p[0] - q[0]) > DEEP + 0.5 * abs(p[1] - q[1]):
                continue
            how, two = near, (points(ways, away, a, b), points(ways, away, c, d))
            if known is not None:                                                                    # is it as wide as the one that we know?
                _, u, v, _ = corners(*two)
                how = math.hypot(*((u + v) / 2 - known[0]))
                if abs(math.hypot(*(u - v)) - known[1]) > ALIKE[0] + ALIKE[1] * known[1]:
                    continue
            if best is None or how < best[0]:
                best = how, two
    return None if best is None else best[1]


def points(ways, away, a, b):
    """The outline of one thing, on both ends half a step further: there it ends"""
    there = a + np.flatnonzero(np.isfinite(away[a:b + 1]))                                           # one or two directions in it may show nothing
    w, r = ways[there].copy(), away[there]
    w[0], w[-1] = w[0] + FINE / 2, w[-1] - FINE / 2
    return np.stack([r * np.cos(w), r * np.sin(w)], 1)


def edge(ways, away, a, b, end):
    """The corner of the side that a thing shows to us: end = 1 the right one, -1 the left one"""
    P = points(ways, away, a, b)
    P = P[np.hypot(P[:, 0], P[:, 1]) < away[a:b + 1].min() + FACE + 0.6]
    return P[-1] if end > 0 else P[0]


def corners(left, right):
    """The four corners of their near sides, from left to right: outer and inner one of the left car, inner and outer one of the right car"""
    near = lambda P: P[np.hypot(P[:, 0], P[:, 1]) < np.hypot(P[:, 0], P[:, 1]).min() + FACE].mean(0)
    side = near(left) - near(right)
    for _ in range(3):
        side = side / math.hypot(*side)                                                              # to the left, along the line of both cars
        ahead = np.array([side[1], -side[0]])
        out = []
        for P in (left, right):
            s, u = P @ ahead, P @ side
            for near in np.sort(s):                                                                  # a line of the road that touches the car makes single points seem nearer: they are no side
                on = (s > near - 0.01) & (s < near + FACE)
                if np.ptp(u[on]) > SIDE_CM:
                    break
            else:
                on = s < s.min() + FACE
            s0 = float(np.median(s[on]))
            out += [ahead * s0 + side * u[on].max(), ahead * s0 + side * u[on].min()]
        side = np.polyfit([q @ side for q in out], [q @ ahead for q in out], 1)[0] * ahead + side     # the line through all four
    return out


class Gap:
    """The space between two cars on the floor on which we add up our own drive: a Kalman filter for the four corners (cm)"""

    def __init__(self):
        self.m, self.P = np.zeros(8), np.eye(8) * 1e6
        self.looks, self.pose, self.at = 0, None, None     # so many looks; where we were at the last one; where the last one was that counted fully

    def add(self, four, pose):
        """One more look: the four corners from the lens"""
        self.drove(pose)
        same = self.at is not None and math.hypot(pose[0] - self.at[0], pose[1] - self.at[1]) < 0.4
        self.at = self.at if same else pose
        c, s = math.cos(pose[2]), math.sin(pose[2])
        lens = np.array([pose[0] + AHEAD * c, pose[1] + AHEAD * s])
        for k, p in enumerate(four):
            away = math.hypot(*p)
            along, across = 0.5 * away * away * other.ROW / LENS[6] + 0.25, 0.12 + 0.005 * away      # so unsure is this look, along and across it (cm)
            d = np.array([p[0] * c - p[1] * s, p[0] * s + p[1] * c]) / away
            for to, z, err in ((d, away, along), (np.array([-d[1], d[0]]), 0.0, across)):
                H = np.zeros(8)
                H[2 * k:2 * k + 2] = to
                off, S = z + float(to @ lens) - float(H @ self.m), float(H @ self.P @ H) + err * err * (SAME_LOOK if same else 1.0)
                if self.looks and abs(off) > 4 * math.sqrt(S) + 1.0:
                    continue
                K = self.P @ H / S
                self.m, self.P = self.m + K * off, self.P - np.outer(K, H @ self.P)
        self.looks += 1

    def drove(self, pose):
        """Our own drive since the last look is not known exactly: all four corners together may be somewhere else, as seen from us"""
        if self.pose is not None:
            x, y = pose[0] - self.pose[0], pose[1] - self.pose[1]
            gone = math.hypot(x, y) * (BACKWARDS if x * math.cos(pose[2]) + y * math.sin(pose[2]) < 0 else 1.0)      # how fast it rolls backwards it hardly knows
            self.lost(pose, DRIFT * gone, DRIFT_TURN * gone)
            self.P = self.P + np.eye(8) * (CORNER * gone) ** 2
        self.pose = pose

    def lost(self, pose, shift, turn):
        """The space as a whole may be somewhere else, as seen from us: so many cm and rad. How wide it is stays known"""
        from_us = self.corners - np.array(pose[:2])
        for g, err in ((np.tile([1.0, 0.0], 4), shift), (np.tile([0.0, 1.0], 4), shift), (np.stack([-from_us[:, 1], from_us[:, 0]], 1).ravel(), turn)):
            self.P = self.P + np.outer(g, g) * err * err

    @property
    def corners(self):
        return self.m.reshape(4, 2)

    def place(self):
        """Its middle (x, y), its direction (rad) and how wide it is (cm)"""
        P = self.corners
        side = P[1] - P[2]
        for _ in range(2):
            side = side / math.hypot(*side)
            ahead = np.array([side[1], -side[0]])
            side = np.polyfit(P @ side, P @ ahead, 1)[0] * ahead + side
        side = side / math.hypot(*side)
        return (P[1] + P[2]) / 2, math.atan2(-side[0], side[1]), float((P[1] - P[2]) @ side)

    def seen_from(self, x, y, way):
        """Our rear axle as the space sees it: cm behind the line of the near sides (less than 0: before it), cm left of its middle, heading against its direction"""
        (a, b), to, _ = self.place()
        c, s = math.cos(to), math.sin(to)
        return c * (x - a) + s * (y - b), c * (y - b) - s * (x - a), math.remainder(way - to, 2 * math.pi)


def steer_in(s, e, turn):
    """How sharply to turn (1/cm, + = left) to come straight before the space, and then along its middle"""
    left = -ALIGN - s
    if left > 6.0 and abs(turn) < 1.2:
        return math.cos(turn) ** 3 * (-6 * e - 4 * math.tan(turn) * left) / (left * left)             # the start of the smooth curve that ends straight on the middle line
    to = math.atan2(-e, AIM) - turn
    return 2 * math.sin(to) / math.hypot(AIM, e)


def way_in(s, e, turn, wide, tight, k=0.0, v=IN_V, deep=IN_DEEP):
    """Drives in, only in its head. tight = the sharpest bend to the left and to the right (1/cm), k = how far the wheels are turned now. -> so much space stays to the cars at the narrowest place (cm)"""
    room, dt = (wide - WIDE) / 2, 0.02
    for _ in range(400):
        k += (min(max(steer_in(s, e, turn), -tight[1]), tight[0]) - k) * dt / LAG
        turn += k * v * dt
        c, q = math.cos(turn), math.sin(turn)
        s, e = s + v * dt * c, e + v * dt * q
        if s > -NOSE - 2.0:
            for x, y in BODY:
                if s + x * c - y * q > -0.3:
                    room = min(room, wide / 2 - abs(e + x * q + y * c))
        if s > deep:
            return room - 3.0 * max(abs(turn) - 0.08, 0.0)                                           # and it shall not stand there crooked
        if abs(turn) > 1.5:
            break
    return -9.9


def way_back(s, e, turn, cm, side, tight):
    """Where it is after so many cm backwards. side = 1: the wheels are turned to the left, -1 to the right, 0 straight"""
    k = side * tight[0 if side > 0 else 1]
    for _ in range(6):
        half = turn - k * cm / 12
        s, e, turn = s - cm / 6 * math.cos(half), e - cm / 6 * math.sin(half), turn - k * cm / 6
    return s, e, turn


def face_it(s, e, turn, tight):
    """It does not see both cars from here: how far back (cm), with the wheels to which side, until it faces the space?"""
    ways = [(abs(math.remainder(math.atan2(-e1, -s1) - turn1, 2 * math.pi)), float(cm), side) for cm in np.arange(6.0, BACK_MOST, 3.0) for side in (0, 1, -1) for s1, e1, turn1 in [way_back(s, e, turn, cm, side, tight)]]
    return next((q[1:] for q in ways if q[0] < FACES), min(ways)[1:])


def plan(s, e, turn, wide, tight, back=BACK_MOST):
    """How to come in from here? -> (so many cm back first, with the wheels to which side, so much space stays at the narrowest place)"""
    best, good = (0.0, 0, way_in(s, e, turn, wide, tight)), GOOD * (wide - WIDE) / 2
    for cm in np.arange(6.0, back + 0.1, 3.0):
        if best[2] >= good:
            break
        for side in (0, 1, -1) if s < -NOSE - 1.0 else (0,):                                         # with the nose between the cars only straight
            room = way_in(*way_back(s, e, turn, cm, side, tight), wide, tight)
            if room > best[2] + 0.1:
                best = float(cm), side, room
    return best


class Parking:
    """phase: None = nothing to do, look = a sign P is near, stand = it stands and measures, in = it drives in, back = it goes back a bit, parked, no = no place for us"""

    def __init__(self):
        self.phase, self.gap, self.eye, self.word = None, None, None, ""
        self.t0, self.t_still, self.t_said, self.t_two = 0.0, None, -1e9, -1e9                       # when it began to look for this place; since when it stands; when it said no; when it saw two cars last
        self.looks, self.tries, self.odd, self.now = 0, 0, 0, None
        self.to_go, self.side, self.s0, self.enough = 0.0, 0, 0.0, False                             # backwards: how far (cm), the wheels to which side, where it began, is it far enough?
        self.sign = None                                                                             # where the sign stands, on the floor on which we add up our own drive
        self.fits = False                                                                            # measured from near: it is wide enough
        self.before = STAND                                                                          # so far before the space it stands to measure it (cm)
        self.closed, self.deep = False, IN_DEEP                                                      # the two cars close our road, there is no way past them; how deep it drives in (cm)
        self.throttle, self.steer = None, 0x80

    @property
    def drives(self):
        """Our car is on its own now: the race program does not steer"""
        return self.phase in ("stand", "in", "back", "parked") or self.phase == "no" and self.closed

    @property
    def looks_now(self):
        return self.phase in ("look", "stand", "in", "back") or self.phase == "no" and self.closed

    def go(self, phase, word=""):
        self.phase, self.t_still, self.looks, self.word = phase, None, 0, word or self.word
        self.throttle = Throttle()

    def look(self, eyes, img, t, pose, card=None):
        """One picture. eyes = the race program's eyes for other cars; card = where the sign stands, from the lens (cm)"""
        if eyes is None or eyes.paper is None:
            return
        if self.eye is None or max(abs(a - b) for a, b in zip(self.eye.lens, LENS)) > 0.0008:
            self.eye = Eye(LENS)
        away = self.eye.feet(img, eyes.paper)
        c, s = math.cos(pose[2]), math.sin(pose[2])
        floor = lambda x, y: np.array([pose[0] + (AHEAD + x) * c - y * s, pose[1] + (AHEAD + x) * s + y * c])
        self.sign = self.sign if card is None else floor(*card)
        known = None if self.gap is None else self.gap.place()[0] - floor(0.0, 0.0)                  # the place we know, from the lens
        known = None if known is None else np.array([known[0] * c + known[1] * s, known[1] * c - known[0] * s])
        away = np.where(away > NEAR, away, np.inf)
        two = side_by_side(self.eye.ways, away, card, None if known is None else (known, self.gap.place()[2]))
        if two is None and self.phase == "look" and self.gap is not None:                            # perhaps the one that we know is not there at all
            two = side_by_side(self.eye.ways, away, card)
        if two is None or self.sign is None:
            return
        four = corners(*two)
        m = (four[1] + four[2]) / 2
        if math.hypot(*(floor(*m) - self.sign)) > NEAR_IT:
            return
        self.t_two = t
        if self.phase == "no":
            return
        if known is not None and math.hypot(*(m - known)) > 3.0 + 0.08 * math.hypot(*m) + 1.5 * math.sqrt(self.gap.P.diagonal().max()):      # another one. The place that we know stays, unless the new one is nearer to us
            self.odd += 1
            if self.phase in ("in", "back") or self.gap.looks >= AGREE and math.hypot(*m) > math.hypot(*known) or self.phase == "stand" and self.odd < OTHER_ONE:
                return
            self.gap = None
        self.gap, self.odd = self.gap or Gap(), 0
        self.gap.add(four, pose)
        self.looks += 1
        if card is not None:                                                                         # does the sign itself stand behind the space, or in it?
            s, e, _ = self.gap.seen_from(*floor(*card), 0.0)
            self.deep = min(IN_DEEP, s - NOSE - BEFORE_IT) if abs(e) < PHONE and s > -3.0 else IN_DEEP

    def decide(self, t, driver, near):
        """What now? near = the sign P is before us and has not had its turn yet. Says True when the sign has had its turn"""
        X = driver.lane.X.copy()
        self.now, v = (t, driver.pose, X), float(X[3])
        if self.phase == "no":
            if t - (self.t_two if self.closed else self.t_said) > (GONE_S if self.closed else SAYS_S):
                self.phase, self.closed = None, False
        elif self.phase is None:
            if near and driver.back is None:
                self.gap, self.sign, self.tries, self.t0, self.deep, self.before, self.fits = None, None, 0, t, IN_DEEP, STAND, False
                self.go("look", "PARKING: looks for two cars")
        elif self.phase == "look":
            if not near:                                                                             # the sign is behind us
                return self.no(t, "no two cars side by side")
            if self.gap is not None and self.gap.looks >= AGREE and self.gap.seen_from(*driver.pose)[0] > -self.before - 0.15 * v:
                self.go("stand", "PARKING: measures the space")
        elif self.phase == "parked":
            pass
        elif t - self.t0 > LONGEST_S:
            return self.no(t, "it does not get in")
        elif self.phase == "stand":
            self.t_still = None if abs(v) > STILL else self.t_still or t
            if self.t_still is None:
                self.looks = 0
            elif t - self.t_still > STANDS_S and (self.looks >= LOOKS or t - self.t_still > 2 * STANDS_S):
                return self.judge(t, driver)
        else:
            tight, (x, y, way, v) = [SWING * q for q in driver.limits()], driver.ahead((t, np.array([*driver.pose, *X[3:]])), t)
            (s, e, turn), wide = self.gap.seen_from(x, y, way), self.gap.place()[2]
            if self.phase == "in":
                if s < -NOSE - 1.0 and (self.tries < TRIES and way_in(s, e, turn, wide, driver.limits(), float(X[4])) < TURN_BACK or s > -CLOSER and wide < WIDE + 2 * TIGHT):
                    self.go("stand", "PARKING: once more")
            else:
                on = rolls_on(driver.lane.car, v)
                gone = self.s0 - s + on
                self.enough = self.enough or gone > self.to_go + 4 or gone > 0.6 * self.to_go and way_in(*way_back(s, e, turn, on, self.side, tight), wide, tight) >= GOOD * (wide - WIDE) / 2
                if self.enough and abs(float(X[3])) < STILL:
                    self.go("stand")
        return False

    def judge(self, t, driver):
        """It has measured. Is this a place for us, and how do we get in from here?"""
        if self.gap is None or self.gap.looks < AGREE:
            return self.no(t, "no two cars side by side")
        wide, (s, e, turn) = self.gap.place()[2], self.gap.seen_from(*driver.pose)
        tight = [SWING * q for q in driver.limits()]
        if self.looks < FEW and self.tries < TRIES:
            if s > -STAND and abs(math.remainder(math.atan2(-e, -s) - turn, 2 * math.pi)) > 2 * FACES:
                return self.back(*face_it(s, e, turn, tight), s)
            self.before = max(CLOSER, min(STAND, -s - 8.0))
            self.go("look", "PARKING: closer, to measure it")
            return False
        if s > -CLOSER - 3:
            self.fits = wide >= WIDE + 2 * ROOM
        if not self.fits and wide < WIDE + 2 * ROOM:
            if s > -CLOSER - 3:
                return self.no(t, "only %.1f cm" % wide)
            self.before = CLOSER
            self.go("look", "PARKING: closer, to measure it")
            return False
        if self.deep < 0.0:
            return self.no(t, "something stands in it")
        to_go, side, room = plan(s, e, turn, wide, tight, BACK_MOST if self.tries < TRIES else 0.0)
        if room < TOUCH:
            return self.no(t, "too far to the side")
        if to_go:
            return self.back(to_go, side, s)
        self.go("in", "PARKING: about %.0f cm, drives in" % wide)                                    # with a camera that is a bit tilted it is up to 1 cm wrong: no digit more than it is worth
        return False

    def back(self, cm, side, s):
        self.to_go, self.side, self.s0, self.enough, self.tries = cm, side, s, False, self.tries + 1
        self.go("back", "PARKING: back a bit first")
        return False

    def no(self, t, why):
        self.phase, self.t_said, self.t_two, self.word = "no", t, t, "NO PARKING: " + why
        return True

    def says(self, t):
        """The words for the screen"""
        return self.word if self.phase else ""

    def command(self, t, driver):
        """Steering byte, throttle byte, word"""
        t0, pose, X = self.now
        if self.phase not in ("in", "back"):
            self.steer = 0x80
            return 0x80, 0x80, "PARKED" if self.phase == "parked" else "PARKING"
        x, y, way, v = driver.ahead((t0, np.array([*pose, *X[3:]])), t)                              # where it is when this command begins to work
        car = driver.lane.car
        if self.phase == "back":
            self.steer = wheel_byte(driver, self.side * SWING * driver.limits()[0 if self.side > 0 else 1], v) if self.side else 0x80
            return self.steer, 0x80 if self.enough else BACK_GAS if v > -BACK_V else BACK_HOLD, "PARKING"
        s, e, turn = self.gap.seen_from(x, y, way)
        if s + rolls_on(car, v) > self.deep:
            self.phase, self.word, self.steer = "parked", "PARKED between the two cars", 0x80
            return 0x80, 0x80, "PARKED"
        self.steer = wheel_byte(driver, steer_in(s, e, turn), v)
        return self.steer, self.throttle.byte(IN_V, v, car, float(np.interp((self.steer - 64) / 1.28, WHEEL, BEND)), t, float(X[3])), "PARKING"


def rolls_on(car, v):
    """So far it still rolls, forwards or backwards, when the throttle goes off (cm). The throttle works a bit later than the wheels"""
    way = abs(v) * GAS_LATER
    while abs(v) > 2.0 and way < 40:
        v = car.push(v, 0.0, 0x80, 0.04)[0]
        way += abs(v) * 0.04
    return way


def wheel_byte(driver, k, v):
    """The steering byte for a bend (1/cm), as RaceDriver.act() does it"""
    left, right = driver.limits()
    if k > FULL * left or k < -FULL * right:
        return 0x00 if k > 0 else 0xFF
    return int(min(max(round(64 + 1.28 * float(np.interp(-k, -driver.turning(v), WHEEL))), 0), 255))
