"""Finds the dashed middle line in one 640x360 camera picture. Same answers as the first eyes.py of 24 Dec 2026, but much faster.

Idea: 1. everything clearly darker than the board around it is ink  2. a dash is a short piece of ink, an edge line is a long one
3. the middle line = dashes that stand one behind the other. Sizes are only compared loosely, because every board is hand drawn."""
import threading
from math import hypot

import cv2
import numpy as np

HORIZON = 187          # picture row where the floor ends; it moves with the tilt of the camera: race_driver.sits()
CAM_H, FOCAL = 3.2, 352.0     # lens height in cm, focal length in pixels
SMALL = (320, 180)                     # the brightness of the board is read from a small picture
AREA = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (75, 75))[::2, ::2].copy()
STEPS = np.linspace(0.05, 0.95, 60)
COS40 = float(np.cos(np.radians(40)))
CLOCKWISE = True                       # a line that crosses in front of the car: go right. False = the other way round the track, go left
LIMITS = (0.58, 0.72, 0.82)            # black ink first, then pale ink; the darker find wins
DIM = 55                               # a board darker than this is no board
MANY = 400                             # more pieces of ink than this are no board (a disturbed picture): only the biggest ones are looked at
PALE = 14.0                            # pale ink is only a line when it is so long (cm): two or three dashes may run together in it
R = len(AREA) // 2                     # AREA reaches this far (19)


def _lines():
    """AREA as a pile of lines, each two rows high: [(half its width, [first rows])], short lines first."""
    half = {k - R: int(row.sum()) // 2 for k, row in enumerate(AREA) if row.any()}
    done, out = dict.fromkeys(half, 0), {}
    for k in sorted(half, key=lambda q: -abs(q + 0.5)):                            # from outside to the middle
        if done[k] < half[k]:
            a = k if k < 0 else k - 1                                              # the neighbour nearer to the middle is as wide or wider
            done[a] = done[a + 1] = half[k]
            out.setdefault(half[k], []).append(a)
    return sorted(out.items())


LINES = _lines()


class Desk:
    """Memory for the steps in between, used again for every picture: fresh memory costs time on a busy laptop."""

    def __init__(self, top):
        w, h = SMALL
        self.top, self.r0 = top, max((top - 1) // 2, 0)                            # r0 = first row of the small picture that counts
        self.f0 = max(self.r0 - 2 * R, 0)                                          # and the first one that can change it
        self.rows, self.wide = h - self.r0, 2 * (w + 2 * R)                        # gray and red side by side, empty space between them
        self.places = slice(0, w), slice(w + 2 * R, 2 * w + 2 * R)
        self.ch = np.empty((2, 2 * (h - self.f0), 2 * w), np.uint8)
        self.big = np.empty((2, 2 * self.rows, 2 * w), np.uint8)
        self.a = np.zeros((self.rows + 3 * R, self.wide), np.uint8)
        self.b = np.full((self.rows + 2 * R, self.wide), 255, np.uint8)
        self.work = np.empty((4, self.a.size), np.uint8)
        self.n = 2 * h - top                                                       # rows of the full picture, from top down
        self.high = self.n + 2 - self.n % 2                                        # one or two empty rows after each mask, two empty columns before it
        self.times = np.empty((2, self.n, 2 * w), np.float32)
        self.mask = np.zeros((len(LIMITS), self.high, 2 * w + 2), bool)
        self.lab = np.empty((len(LIMITS) * self.high, 2 * w + 2), np.int32)
        self.edge = np.zeros(self.mask.size, bool)

    def spread(self, flat, rows, pick):
        """Biggest (np.maximum) or smallest (np.minimum) pixel under AREA for rows R .. R + rows. The same as cv2.dilate / cv2.erode."""
        wide, n, size = self.wide, 1, flat.size - self.wide
        a, b, line, out = self.work
        out, empty = out[:rows * wide], True
        pick(flat[:size], flat[wide:], out=a[:size])                               # two rows
        for half, starts in LINES:
            while n <= half:                                                       # a[i] = pixels i .. i + n - 1
                size -= n
                pick(a[:size], a[n:n + size], out=b[:size])
                a, b, n = b, a, 2 * n
            more = 2 * half - n
            pick(a[:size - more], a[more:size], out=line[:size - more])
            for q in starts:
                q = (R + q) * wide - half
                if empty:
                    out[:], empty = line[q:q + rows * wide], False
                else:
                    pick(out, line[q:q + rows * wide], out=out)
        return out.reshape(rows, wide)

    def boards(self, img):
        """[(channel, board without its ink)] from row top down, for gray and red. Red too: lamps make ink look grey on pink."""
        r0, f0, rows, (w, h) = self.r0, self.f0, self.rows, SMALL
        if img.shape != (2 * h, 2 * w, 3):
            raise ValueError("eyes.py needs a 640x360 color picture, this one is " + str(img.shape))
        cut = img[2 * f0:]
        cv2.cvtColor(cut, cv2.COLOR_BGR2GRAY, self.ch[0])
        cv2.extractChannel(cut, 2, self.ch[1])
        for ch, p in zip(self.ch, self.places):
            cv2.resize(ch, (w, h - f0), self.a[f0 - r0 + 2 * R:rows + 2 * R, p], interpolation=cv2.INTER_AREA)
        wide_open, k = self.spread(self.a.ravel(), rows + R, np.maximum), max(R - r0, 0)
        for p in self.places:
            self.b[k:rows + R, p] = wide_open[k:, p]
        closed = self.spread(self.b.ravel(), rows, np.minimum)
        for big, p in zip(self.big, self.places):
            cv2.resize(closed[:, p], (2 * w, 2 * rows), big)
        return [(ch[self.top - 2 * f0:], big[self.top - 2 * r0:]) for ch, big in zip(self.ch, self.big)]

    def pieces(self, img):
        """All pieces of ink of 12 pixels or more, for each limit: [(limit, its mark, x, y, w, h, pixels, u, v)]. Marks are in self.lab."""
        for (ch, board), times in zip(self.boards(img), self.times):
            cv2.threshold(board, DIM - 1, 255, cv2.THRESH_TOZERO, board)
            cv2.divide(board, cv2.max(ch, 1), times, 1, cv2.CV_32F)                # how many times brighter is the board?
        times = np.maximum(self.times[0], self.times[1], out=self.times[0])
        for limit, mask in zip(LIMITS, self.mask):
            np.greater(times, 1.00003 / limit, out=mask[:self.n, 2:])
        n, self.lab = cv2.connectedComponents(self.mask.view(np.uint8).reshape(self.lab.shape), self.lab, 8)
        s = self.mask.ravel()                                                      # runs of ink: where does it begin and end?
        np.bitwise_xor(s[1:], s[:-1], out=self.edge[1:s.size])
        bits = np.packbits(self.edge)
        some = np.flatnonzero(bits)                                                # first 8 pixels at once
        k = np.flatnonzero(np.unpackbits(bits[some]))
        k = some[k >> 3] * 8 + (k & 7)
        begin, long = k[0::2], k[1::2] - k[0::2]
        i = self.lab.ravel()[begin]
        y, x = np.divmod(begin, self.lab.shape[1])
        x -= 2
        self.runs = i, x, y, long, n
        area = np.bincount(i, long, n)
        big = np.flatnonzero(area >= 12)
        if len(big) > MANY:
            big = np.sort(big[np.argpartition(area[big], -MANY)[-MANY:]])
        u, v = np.bincount(i, long * x + long * (long - 1) / 2, n), np.bincount(i, long * y, n)
        x0, y0, x1, y1 = np.full(n, 9999), np.full(n, 9999), np.zeros(n, int), np.zeros(n, int)
        np.minimum.at(x0, i, x)
        np.minimum.at(y0, i, y)
        np.maximum.at(x1, i, x + long)
        np.maximum.at(y1, i, y + 1)
        k, y = np.divmod(y0[big], self.high)
        return zip(k.tolist(), big.tolist(), x0[big].tolist(), y.tolist(), (x1 - x0)[big].tolist(), (y1 - y0)[big].tolist(),
                   area[big].tolist(), (u[big] / area[big]).tolist(), (v[big] / area[big] - k * self.high).tolist())

    def draw(self, marks):
        """A picture with all pixels of these pieces"""
        i, x, y, long, n = self.runs
        chosen = np.zeros(n, bool)
        chosen[marks] = True
        chosen = np.flatnonzero(chosen[i])
        begin, long = (y[chosen] % self.high + self.top) * 640 + x[chosen], long[chosen]
        walls, stop = np.zeros((360, 640), np.uint8), np.cumsum(long)
        if len(stop):
            walls.ravel()[np.repeat(begin - stop + long, long) + np.arange(stop[-1])] = 1
        return walls


ROOM = threading.local()


def desk(top):
    """Every thread has its own"""
    if getattr(ROOM, "desk", None) is None or ROOM.desk.top != top:
        ROOM.desk = Desk(top)
    return ROOM.desk


def ink(img, top):
    """Share of the board's brightness from row top down, 1 = board, 0 = black."""
    out = None
    for ch, board in desk(top).boards(img):
        r = ch.astype(np.float32) / np.maximum(board, 1)
        r[board < DIM] = 1.0
        out = r if out is None else np.minimum(out, r)
    return out


def solid(piece, a):
    """How much of its own outline a piece of ink fills. A dash is one stroke: about 0.9. The "#1" written on the board: about 0.6."""
    edge = max(cv2.findContours(piece.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
    hull = cv2.convexHull(edge)
    return a / (cv2.contourArea(hull) + cv2.arcLength(hull, True) / 2 + 1)


def middle(q):
    """The median. For so few numbers python is faster than numpy."""
    q, n = sorted(q), len(q)
    return (q[(n - 1) // 2] + q[n // 2]) / 2


def on_board(img, x, y, w, h, horizon):
    """Is the same board on both sides of this piece of ink? At the edge of a board there is floor on one side."""
    v = y + h / 2 - horizon
    a, b = int(max(2, 0.5 * v * v / (CAM_H * FOCAL))), int(max(3, 0.5 * v / CAM_H))      # half a centimetre in rows, in columns
    up, down = img[max(y - a - 2, 0):y - a + 1, x:x + w], img[y + h + a - 1:y + h + a + 2, x:x + w]
    left, right = img[y:y + h, max(x - b - 2, 0):max(x - b + 1, 1)], img[y:y + h, x + w + b - 1:x + w + b + 2]
    for one, other in ((up, down), (left, right)):
        if one.size and other.size:
            one, other = one.tobytes(), other.tobytes()
            for c in (1, 2):                                                             # green, red
                p, q = middle(one[c::3]), middle(other[c::3])
                if min(p, q) < 0.72 * max(p, q):
                    return False
    return True


def dashes(img, horizon=None):
    """[(u, v, scale, length cm, ink)] nearest first. scale = pixels per cm at that row. ink + 1 = the edge of the picture cuts this dash: only a part of it is seen."""
    horizon = HORIZON if horizon is None else horizon
    top = horizon + 14                                     # above this row there is no floor
    d, found, walls, pale = desk(top), [], [], set()       # walls = long ink, the edge lines of the lanes; pale = long only when paler ink counts too
    for k, i, x, y, w, h, a, u, v in d.pieces(img):
        v += top
        s = (v - horizon) / CAM_H                          # pixels per cm sideways at this row
        ahead = CAM_H * FOCAL / (max(y + top, horizon + 8) - horizon) - CAM_H * FOCAL / (y + top + h - horizon)
        length = hypot(ahead, w / s)                       # in cm, because the dashes of the long white board are big
        side = x <= 1 or x + w >= 639
        if (side and a > 150 and length > 6.5) or (length > 9.0 and (w > 110 or a > 150)):
            if LIMITS[k] < 0.8:
                walls.append(i)
                continue
            if length > PALE:
                pale.add(i)
        cut = side or y + h >= d.n - 1
        if (side and a < 150) or not 0.5 <= length <= 9.0 or a / s ** 2 > 14:
            continue
        if any(x - 2 <= q[0] <= x + w + 2 and y + top - 2 <= q[1] <= y + top + h + 2 for q in found):
            continue                                       # the same dash, already found darker
        piece = d.lab[k * d.high + y:k * d.high + y + h, x + 2:x + 2 + w] == i
        if not 0.15 <= middle(piece.sum(1).tolist()) / s <= 6.0:                   # width in cm
            continue
        if 60 <= a < 0.68 * w * h and solid(piece, a) < 0.68:                      # one that fills its box is solid for sure
            continue
        if on_board(img, x, y + top, w, h, horizon):
            rows, per_row = np.arange(y, y + h) + top - horizon, piece.sum(1)            # far rows show more floor: they count more
            size = per_row / rows.astype(float) ** 3
            left = (piece * np.arange(x, x + w)).sum(1) / np.maximum(per_row, 1)
            v = horizon + 1 / max((size / rows).sum() / size.sum(), 1e-6)
            u = 320 + (v - horizon) * (size * (left - 320) / rows).sum() / size.sum()
            found.append((u, v, s, length, float(np.add.reduce(1 / d.times[0][y:y + h, x:x + w][piece])) / a + cut, k, y, x + 2 + int(piece[0].argmax())))
    long = pale.union(walls)                               # a dark piece that goes on in paler ink on both sides: far away a solid line looks like dashes
    found = [q[:5] for q in found if not any(int(d.lab[k * d.high + q[6], q[7]]) in long for k in range(q[5] + 1, len(LIMITS)))]
    return sorted(found, key=lambda q: -q[1]), d.draw(walls)


def floor(u, v, horizon=None):
    horizon = HORIZON if horizon is None else horizon
    x = CAM_H * FOCAL / max(v - horizon, 1.0)
    return x, -(u - 320.0) * x / FOCAL                     # cm ahead, cm to the left


def middle_line(img, horizon=None, left_ok=False):
    """The dashed line as [(cm ahead, cm left, u, v)], nearest first. Empty list = not seen.
    left_ok = the car is following a left bend right now, so a line that leads far to the left is fine."""
    horizon = HORIZON if horizon is None else horizon
    D, walls = dashes(img, horizon)
    D = [q for q in D if q[1] > horizon + 16]
    N = len(D)
    if N < 3:
        return []
    P = [floor(q[0], q[1], horizon) for q in D]
    X, Y = np.array(P).T
    G = np.hypot(X[:, None] - X, Y[:, None] - Y).tolist()                          # all distances, cm
    far = np.hypot(X, Y).tolist()
    near = [sorted((k for k in range(N) if k != i and 1.4 <= G[i][k] <= 11.0), key=lambda k: G[i][k]) for i in range(N)]
    best, best_score, known = [], 0.0, {}

    def crosses(i, k):
        """A solid edge line between two dashes: they are not in the same lane."""
        if (i, k) not in known:
            u = (D[i][0] + STEPS * (D[k][0] - D[i][0])).astype(int)
            v = (D[i][1] + STEPS * (D[k][1] - D[i][1])).astype(int)
            known[(i, k)] = bool(walls[v, u].any())
        return known[(i, k)]

    def grow(path):
        nonlocal best, best_score
        i = path[-1]
        if len(path) >= 3:
            steps = [G[a][b] for a, b in zip(path, path[1:])]
            m = sum(steps) / len(steps)
            even = (sum((q - m) ** 2 for q in steps) / len(steps)) ** 0.5 / m
            dark = sum(1 - D[k][4] for k in path[:3]) / 3
            score = (min(len(path), 5) + 3 * dark - 2.5 * even) - 0.18 * far[path[0]] - 0.12 * abs(P[path[0]][1])
            a, b = P[path[0]], P[path[2]]
            way = float(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0])))          # where the line leads: 0 = ahead, 90 = left, -90 = right
            way = -way if CLOCKWISE else way                                       # now + = the way round the track
            score -= (0.1 * max(0.0, -way - 90.0) if left_ok else 0.2 * max(0.0, -way - 45.0)) + 0.1 * max(0.0, way - 105.0)
            if sorted(D[k][3] for k in path[:3])[1] < 1.0:                         # specks shorter than 1 cm are no dashes
                score = 0.0
            if sum(D[k][4] < 0.70 for k in path) < 2 or D[path[0]][4] > 0.68:      # a joint in the floor is only a little darker
                score = 0.0
            if score > best_score:
                best, best_score = list(path), score
        if len(path) >= 6:
            return
        for k in [k for k in near[i] if k not in path][:4]:
            if len(path) >= 2:
                j = path[-2]
                turn = (P[i][0] - P[j][0]) * (P[k][0] - P[i][0]) + (P[i][1] - P[j][1]) * (P[k][1] - P[i][1])
                if turn < COS40 * G[j][i] * G[i][k] or not 0.4 < G[i][k] / G[j][i] < 2.5:
                    continue
            if not crosses(i, k):
                grow(path + [k])

    for i in sorted(range(N), key=lambda k: far[k])[:5]:
        if far[i] <= 18 and D[i][4] < 0.72:
            grow([i])
    if best:                                               # begin at the dash that is nearest to the car
        best = best[min(int(np.argmin([far[k] for k in best])), len(best) - 2):]
    return [(P[k][0], P[k][1], D[k][0], D[k][1]) for k in best]
