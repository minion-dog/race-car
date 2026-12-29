"""A road that splits in two, and NO ENTRY stands on one of the two paths: the car takes the other one.

The race program knows one road without a junction: it follows the dashes and learns the lap from them. So it is told nothing. From the place where the paths part, the closed one is painted
out of its picture, before it looks. What it sees then is a board with one road, and it learns the lap over the open path.

1. find(): from the sign back to the car leads a chain of dashes, that is the closed path. Another chain leaves it somewhere and goes on past the sign: the open path.
   Beside a road without a junction there is no such chain: between the road and the sign lies a solid line, and no dashes lead to it. Then everything stays as it was, the car stands.
2. Only what 3 of the last 5 pictures say counts.
3. hide(): everything on the floor that is nearer to the closed path than to the open one. The dark ink vanishes, light and shadow of the paper stay."""
import math
from collections import deque

import cv2
import numpy as np
from eyes import dashes
from lane import LENS
from race_driver import AHEAD, HALF

from cards import pixel

STEP = 1.4, 11.0                                           # from the middle of one dash to the next one of the same path (cm)
TURN, UNEVEN = math.radians(42), 2.6                       # from one step to the next: at most so far round the corner, and at most so many times as long
LEAVES = 14.0, math.radians(55)                            # but the step with which a path leaves the other one, and the one to the sign, may be so long (cm) and lead so far to the side: there one dash often serves both
STARTS = 22.0, math.radians(38)                            # the first dash before the car is not further away than this (cm) and not further to the side: just before the paths part their last common dash is already below it
FAR, BEGINS = 60.0, 26.0                                   # dashes further away than this are not looked at; the closed path begins at a dash not further away than this (cm)
OPEN, SHUT, APART = 2, 1, 5.0                              # so many dashes only the open path has, and only the closed one; and the last open one and the sign are so far away from the other path (cm)
PALE = 0.85                                                # a dash may be so pale here (the race driver takes only darker ones): those of the open path are far away
VOTES = 3, 5                                               # seen in so many of the last so many pictures
GOES_ON = 30.0                                             # so far behind the sign, and behind the last dash of the open path, a path goes on straight (cm)
WIDE = HALF + 4.0                                          # from the middle of the closed path to the outer edge of its solid line, and a bit more (cm)
DASH = 2.0                                                 # the dash at which they part belongs to both: the closed path begins so far behind its middle (cm)
KEEPS = 60.0                                               # so far the car drives on before the closed path is forgotten (cm): it lies behind it then
GRID = 4                                                   # the hidden part is worked out for every 4th pixel
INK = 75, 41                                               # a line or a dash is not wider and not higher in the picture than this (pixels)
SAME = 20.0                                                # in the next lap: a NO ENTRY so near to the place of the last one (cm along the road) is this one
FAR_OFF = 0.25                                             # from far away the car does not know so well where a sign stands: so many cm more for every cm to go
SOON = 75.0                                                # and so many cm before that place the car knows that it comes


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def chain(P, far, begin, way, size, free, out, blocked):
    """The best chain of dashes from P[begin] on: [index, ..]. far = how far away every point is; out = 1: away from the car, -1: towards it. way (rad), size (cm) = the step that led to its beginning, None = any.
    Its first two steps may be longer and lead further to the side"""
    known, first = {}, STARTS if far[begin] == 0.0 else LEAVES                       # the car itself is the first point

    def rest(before, i, way, size):
        if (before, i) not in known:
            best = 0.0, []
            for k in free:
                x, y = P[k] - P[i]
                step, (most, wide) = math.hypot(x, y), first if i == begin else LEAVES if before == begin else (STEP[1], TURN)
                if (far[k] - far[i]) * out <= 0 or not STEP[0] <= step <= most or size and not 1 / UNEVEN < step / size < UNEVEN:
                    continue
                to = math.atan2(y, x)
                turn = 0.0 if way is None else abs(wrap(to - way))
                if turn > wide or blocked(i, k):
                    continue
                score, more = rest(i, k, to, step)
                score += 1.0 - 0.7 * (turn / TURN) ** 2 - 0.25 * abs(math.log(step / size) if size else 0.0) - 0.02 * step
                if score > best[0]:
                    best = score, [k, *more]
            known[before, i] = best
        return known[before, i]

    return rest(None, begin, way, size)


def away(points, line):
    """How far points are from a line through several places (cm)"""
    points, a, b = np.asarray(points, float), line[:-1], line[1:]
    d = b - a
    k = np.clip(((points[..., None, :] - a) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-9), 0.0, 1.0)
    return np.hypot(*np.moveaxis(points[..., None, :] - a - k[..., None] * d, -1, 0)).min(-1)


def longer(line, cm):
    way = line[-1] - line[-2]
    return np.concatenate([line, [line[-1] + way * cm / max(float(np.hypot(*way)), 1e-6)]])


def find(P, sign, blocked=lambda i, k: False):
    """P = places of the dashes on the floor (cm ahead of the rear axle, cm to the left), sign = where the sign stands. blocked(i, k): does a solid line lie between these two? The sign is number len(P), the car the one after it.
    Returns (closed path, open path), each one a line of places that begins where they part, or None: there are not two paths"""
    n, P = len(P), np.concatenate([np.asarray(P, float).reshape(-1, 2), [sign, (0.0, 0.0)]])      # the last one is the car
    far = np.hypot(P[:, 0], P[:, 1])
    _, back = chain(P, far, n, None, None, [k for k in range(n) if far[k] < FAR], -1, blocked)
    if len(back) < 3 or far[back[-1]] > BEGINS or abs(math.atan2(P[back[-1]][1], P[back[-1]][0])) > STARTS[1] or blocked(n + 1, back[-1]):      # it does not begin at the car
        return None
    ours, best = [n + 1, *back[::-1], n], (0.0, None)      # from the car to the sign
    free = [k for k in range(n) if far[k] < FAR and k not in ours]
    for i in range(len(ours) - 1 - SHUT):                  # do they part behind this dash?
        a, b = P[ours[max(i - 1, 0)]], P[ours[i]]
        way, size = (math.atan2(b[1] - a[1], b[0] - a[0]), float(np.hypot(*(b - a))) if i > 1 else None) if i else (0.0, None)
        score, more = chain(P, far, ours[i], way, size, free, 1, blocked)
        closed = longer(P[ours[i:]], GOES_ON)
        if len(more) >= OPEN and score > best[0] and float(away(P[more[-1]], closed)) > APART and float(away(P[n], P[[ours[i], *more]])) > APART:
            best = score, (closed, longer(P[[*ours[:i + 1], *more]], GOES_ON))
    if best[1] is not None:
        shut = best[1][0]
        shut[0] += (shut[1] - shut[0]) * min(DASH / max(float(np.hypot(*(shut[1] - shut[0]))), 1e-6), 0.9)
    return best[1]


class Forks:
    """Where paths part. One for every drive, the race goes on with what the warm-up lap found"""

    def __init__(self, at=()):
        self.at = list(at)                                 # so many cm the car had driven when its rear axle was beside a NO ENTRY that belonged to another path
        self.votes, self.card, self.two, self.cm = deque(maxlen=VOTES[1]), None, None, 0.0      # what the last pictures of this sign said; which one it is; both paths in the frame of the own drive

    def again(self, cm):
        return Forks(at - cm for at in self.at)

    def knows(self, cm, ring, ahead=0.0):
        """In the last lap a NO ENTRY for the other path stood here. ring = how long a lap is (cm), None = not known yet; ahead = so many cm to go"""
        return any(abs((at - cm + ring / 2) % ring - ring / 2 if ring else at - cm) < SAME + FAR_OFF * ahead for at in self.at)

    def ahead(self, cm, ring):
        """So many cm to the next one of the last lap, None = none is near"""
        return min((q for q in ((at - cm) % ring for at in self.at) if 0.0 < q < SOON), default=None) if ring else None

    def note(self, cm):
        if not any(abs(at - cm) < SAME for at in self.at):
            self.at.append(cm)

    def look(self, img, lane, card, pose, cm):
        """Are there two paths, and does this sign close one of them? pose, cm = where the car is in its own drive"""
        if card.n != self.card:
            self.card = card.n
            self.votes.clear()
        found, walls = dashes(img)
        D = np.array([q[:2] for q in found if q[4] % 1 < PALE], float).reshape(-1, 2)
        x, y = lane.on_floor(D) if len(D) else np.zeros((2, 0))
        ok = np.isfinite(x) & np.isfinite(y)
        P, D = np.stack([x[ok] + AHEAD, y[ok]], 1), D[ok]
        u, v = pixel(LENS, *(np.array(q, float) for q in ((card.x - AHEAD, 5.0), (card.y, 0.0), (0.0, 0.0))))      # the sign, and the floor right before the car
        at, part = np.concatenate([D, np.stack([u, v], 1)]), np.linspace(0.0, 1.0, 24)[1:-1]

        def blocked(i, k):
            u, v = (at[i][:, None] + (at[k] - at[i])[:, None] * part)
            return bool(walls[np.clip(v, 0, 359).astype(int), np.clip(u, 0, 639).astype(int)].any())

        two = find(P, (card.x, card.y), blocked)
        self.votes.append(two is not None)
        if two is not None:
            self.two, self.cm = tuple(self.turned(q, pose) for q in two), cm
        return sum(self.votes) >= VOTES[0]

    @staticmethod
    def turned(q, pose):
        """From the car's own frame into the one in which it adds up its drive"""
        (x, y, way), c, s = pose, math.cos(pose[2]), math.sin(pose[2])
        return np.stack([x + c * q[:, 0] - s * q[:, 1], y + s * q[:, 0] + c * q[:, 1]], 1)

    def hide(self, img, lane, pose, cm):
        """The picture without the closed path"""
        if self.two is None or cm - self.cm > KEEPS:
            self.two = None
            return img
        (x, y, way), c, s = pose, math.cos(pose[2]), math.sin(pose[2])
        shut, free = (np.stack([c * (q[:, 0] - x) + s * (q[:, 1] - y), c * (q[:, 1] - y) - s * (q[:, 0] - x)], 1) for q in self.two)
        X, Y = lane.FX[::GRID, ::GRID] + AHEAD, lane.FY[::GRID, ::GRID]
        near = np.isfinite(X) & np.isfinite(Y) & (X > 0) & (X < FAR + GOES_ON)
        near[near] = away(np.stack([X[near], Y[near]], 1), shut) < WIDE
        spots = np.stack([X[near], Y[near]], 1)
        if len(spots):
            near[near] = away(spots, shut) < away(spots, free) - 0.3
        if not near.any():
            return img
        mask = cv2.resize(near.astype(np.uint8) * 255, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR) > 127
        u, v = np.flatnonzero(mask.any(0)), np.flatnonzero(mask.any(1))
        part = slice(max(v[0] - INK[1], 0), v[-1] + INK[1]), slice(max(u[0] - INK[0], 0), u[-1] + INK[0])
        img, old = img.copy(), img[part]
        bright = cv2.max(*(cv2.morphologyEx(old, cv2.MORPH_CLOSE, np.ones(size, np.uint8)) for size in ((1, INK[0]), (INK[1], 1))))
        img[part][mask[part]] = bright[mask[part]]
        return img
