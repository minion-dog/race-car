"""What the program sees and wants, painted on the floor of the big camera picture (1280 x 720): the path it plans as a coloured carpet with arrows,
the two edges of the road as see-through walls of red and white blocks, and a frame round every dash it has found.

    look = Look()
    look.draw(img, seen)        img is changed; seen = Engine.seen(): marks, edges, plan (x, y, speed), closed, pose, lens. What is missing or odd is left out

Nothing here knows the true board. The road lies in the picture where the program believes it is: seen["pose"] is the car at the moment of this very picture,
seen["lens"] how the camera sits as the program has measured it (without it: LENS of the simulator).
The colour of the path is the speed that is planned there, from red over orange and yellow to green. It is said twice, because colours alone say nothing to some people:
on every 7 cm of road one arrow = fast, two = medium, three close together = slow.
The walls are bright at the road and fade away upwards; the one the car comes close to gets brighter and a bit higher. Their blocks are arrows that point the way"""
import math
from functools import lru_cache

import cv2
import numpy as np

import ui
from camera import sim

TOP, FADE = 392, 34                                                 # the floor of the picture begins in this row; over so many rows the paint comes up out of nothing
FROM, FAR = -1.0, 60.0                                              # the paint begins so far ahead of the camera and ends after so many cm of road
STEP, WIDER = 0.40, 0.055                                          # cm between the points of the carpet near the car, and so much more for every cm further away: near ones are big in the picture
SPOTS = (np.exp(WIDER * np.arange(120)) - 1) * STEP / WIDER         # 0, 0.41, 0.85 ... cm: the points of a line as it is drawn
HALF, RIM = 1.65, 0.28                                              # half its width = half the car; its brighter rim (cm)
SLOW, FAST, TOPS = 0.50, 0.95, (36.0, 60.0)                         # share of the top speed of this lap: at the first one it is all red, at the second one all green; the top speed counts within these (cm/s)
COLORS = np.array([(32, 28, 232), (0, 106, 255), (0, 196, 255), (24, 214, 150), (84, 190, 20)], np.float32)      # from slow to fast (BGR)
ARROWS, CELL = (3, 2, 1), 7.0                                       # slow, medium, fast: so many arrows on every piece of road of so many cm
NEXT, LONG, WING = 1.75, 0.95, 1.15                                 # from arrow to arrow in a group, thickness of an arrow along the road, half its width (cm)
SHADES = 8                                                          # so many steps from slow to medium, and from medium to fast
TABLE = np.stack([np.interp(np.arange(2 * SHADES + 1) / SHADES, (0, 0.5, 1, 1.5, 2), q) for q in COLORS.T], 1)
TABLE, RIMS = TABLE.tolist(), (TABLE + 0.22 * (255 - TABLE)).tolist()      # the colours of the middle and of the rim
HIGH, HIGHER, BLOCK = 2.7, 0.18, 3.0                                # the walls: so high (cm), so much more when the car is close (share), length of a block along the road
BANDS = np.array([0, .10, .26, .48, .72, 1.0])      # they are painted in so many steps of their height, every one a bit fainter than the one below it
AT, CALM, CLOSE = (0, .10, .30, .60, 1), (.95, .74, .50, .20, 0), (1, .97, .84, .46, 0)      # share of the height; how much the wall covers there: the car is far from it, close to it
SHINE, SHINES = (.55, .14, 0, 0, 0), (.80, .36, .08, 0, 0)          # and how much white light is on it
BLOCKS = np.array([(255, 255, 255), (28, 16, 228)], np.float32)     # white and red (BGR)
GAP, POINT = (0.4, 2.2), 1.25                                       # cm between car and edge: here the wall is brightest, from here on it is calm; so far (cm) the arrow of a block sticks out
LINE = 0.24                                                         # the edges of the road: so wide (cm)
BUTTONS = 662                                                       # below this row are the buttons
COVERED = (134, 610, 96), (1128, 596, 112)                          # steering wheel and speedometer (middle, radius): frames under them would only disturb
SIGNS = np.array([(-1, -1), (-1, 1), (1, -1), (1, 1)])[:, None]      # the four corners of a frame round (0, 0), each an angle with six corners of its own:
CORNERS = SIGNS * [(0.5, 1), (1, 1), (1, 0.45), (1, 0.45), (1, 1), (0.5, 1)]      # where it is (share of half the frame),
THICK = SIGNS * [(0, 0), (0, 0), (0, 0), (-1, 0), (-1, -1), (0, -1)]              # and how thick it is
SEAM = SIGNS * [(-1.2, 1.2), (1.2, 1.2), (1.2, -1.2), (-1.2, -1.2), (-1.2, -1.2), (-1.2, -1.2)]      # with a dark seam round it (pixels)
INK, WHITE = (46, 30, 20), (255, 255, 255)


def project(a, b, lens=None):
    """cm ahead of the camera, cm to its left -> column, row of the picture 640 x 360: the exact inverse of sim.floor. lens may have an eighth number: so far to the left it looks (rad)"""
    f, w, cx, cy, p, roll, h, yaw = (*(sim.LENS if lens is None else lens), 0.0)[:8]
    a, b = np.asarray(a, float), np.asarray(b, float)
    if yaw:
        a, b = math.cos(yaw) * a + math.sin(yaw) * b, math.cos(yaw) * b - math.sin(yaw) * a
    z, dn = a * math.cos(p) - h * math.sin(p), a * math.sin(p) + h * math.cos(p)
    flat = np.maximum(np.hypot(b, dn), 1e-9)
    r = np.tan(np.minimum(np.arctan2(flat, z) * w, 1.45)) * f / w / flat
    du, dv, c, s = -b * r, dn * r, math.cos(roll), math.sin(roll)
    return cx + c * du - s * dv, cy + s * du + c * dv


def floor(u, v, lens=None):
    """Column, row of the picture 640 x 360 -> cm ahead of the camera, cm to its left (nan above the floor)"""
    q = (*(sim.LENS if lens is None else lens), 0.0)[:8]
    a, b = sim.floor(np.asarray(u, float), np.asarray(v, float), q[:7])
    c, s = math.cos(q[7]), math.sin(q[7])
    return c * a - s * b, s * a + c * b


def table(P, wide=2):
    """Rows of so many finite numbers; whatever else was in it is gone"""
    try:
        P = np.asarray(P, float)
    except (TypeError, ValueError):
        return np.zeros((0, wide))
    P = P[:, :wide] if P.ndim == 2 and P.shape[1] >= wide else np.zeros((0, wide))
    good = np.abs(P) < 1e5                                          # nan is not smaller than anything
    return P if good.all() else P[good.all(1)]


def points(P, wide=2):
    """A line of points as it should be: finite numbers, no point twice. None if fewer than two are left"""
    P = table(P, wide)
    if len(P) > 1:
        new = np.abs(P[1:, :2] - P[:-1, :2]).max(1) > 1e-3
        P = P if new.all() else P[np.r_[True, new]]
    return P if len(P) > 1 else None

def numbers(q, least):
    """A row of at least so many finite numbers, else None"""
    try:
        q = [float(x) for x in q]
    except (TypeError, ValueError):
        return None
    return q if len(q) >= least and all(map(math.isfinite, q)) else None


def before(P, pose):
    """Points of the map as the camera has them: cm ahead of it, cm to its left (further columns stay)"""
    c, s, x, y = math.cos(pose[2]), math.sin(pose[2]), P[:, 0] - pose[0], P[:, 1] - pose[1]
    out = P.copy()
    out[:, 0], out[:, 1] = c * x + s * y - sim.AHEAD, c * y - s * x
    return out


def ahead(P, closed):
    """The part of a line that begins at the car and goes the way it drives: (points, cm of the whole line at its first point), or None"""
    n, x, y = len(P), P[:, 0], P[:, 1]
    closed = closed and n > 3 and math.hypot(x[0] - x[-1], y[0] - y[-1]) < 15
    on, up = np.empty(n), np.empty(n)
    on[:-1], up[:-1] = x[1:] - x[:-1], y[1:] - y[:-1]
    on[-1], up[-1] = on[-2], up[-2]
    i = int(np.argmin(np.hypot(x - FROM, y) + 25.0 * (on <= 0.5 * np.abs(up))))      # another part of the road, which leads back or crosses this one, may come near
    if math.hypot(x[i] - FROM, y[i]) > 60:
        return None
    k = (i + np.arange(max(n * 9 // 10, 2))) % n if closed else np.arange(i, n)
    if len(k) < 2:
        return None
    A = P[k]
    j = int(np.searchsorted(np.cumsum(np.hypot(A[1:, 0] - A[:-1, 0], A[1:, 1] - A[:-1, 1])), FAR)) + 2
    return A[:j], float(np.hypot(x[1:i + 1] - x[:i], y[1:i + 1] - y[:i]).sum())


def even(P):
    """The line with new points, near the car many, far away few (SPOTS), round where it was only a chain of far points (Catmull-Rom)"""
    s = np.zeros(len(P))
    np.cumsum(np.hypot(P[1:, 0] - P[:-1, 0], P[1:, 1] - P[:-1, 1]), out=s[1:])
    at = SPOTS[:int(np.searchsorted(SPOTS, s[-1]))]
    if len(at) < 2:
        return None
    if len(P) < 3:
        return np.stack([np.interp(at, s, q) for q in P.T], 1)
    i = np.minimum(np.searchsorted(s, at, "right") - 1, len(s) - 2)
    h = (s[i + 1] - s[i])[:, None]
    f, t = (at[:, None] - s[i][:, None]) / h, np.empty((len(P), 2))
    t[1:-1], t[0], t[-1] = (P[2:, :2] - P[:-2, :2]) / (s[2:] - s[:-2])[:, None], (P[1, :2] - P[0, :2]) / s[1], (P[-1, :2] - P[-2, :2]) / (s[-1] - s[-2])
    a, b, ta, tb = P[i, :2], P[i + 1, :2], t[i] * h, t[i + 1] * h
    xy = a + f * (ta + f * (3 * (b - a) - 2 * ta - tb + f * (2 * (a - b) + ta + tb)))
    return xy if P.shape[1] == 2 else np.column_stack([xy, *(np.interp(at, s, q) for q in P[:, 2:].T)])


def pace(v, top):
    """Speeds (cm/s) as numbers from 0 = slow over 1 = medium to 2 = fast"""
    return np.interp(np.nan_to_num(v), (SLOW * top, FAST * top), (0, 2))


def kind(x):
    """0 slow, 1 medium, 2 fast"""
    return 0 if x < 0.5 else 1 if x < 1.5 else 2


def arrows(speed, s, first, lap=None):
    """Where the arrows stand: [(cm from the beginning, 0 slow 1 medium 2 fast)]. s = cm from the beginning to every speed; first = cm of the whole road there, lap = its length (closed):
    so the arrows are fixed to the road and do not swim when the car drives on"""
    a, b = float(s[0]), float(s[-1])
    cell = lap / max(round(lap / CELL), 1) if lap else CELL         # a lap has a whole number of pieces
    out, n = [], math.floor((first + a) / cell)
    for at in np.arange(n, n + math.ceil((b - a) / cell) + 1) * cell - first:
        k = kind(speed[min(int(np.searchsorted(s, at)), len(speed) - 1)])
        out += [(float(at) + NEXT * i, k) for i in range(ARROWS[k]) if a <= at + NEXT * i < b]
    return out

def way_of(P):
    """The direction of a line at each of its points, as unit vectors"""
    t = np.empty((len(P), 2))
    t[1:-1], t[0], t[-1] = P[2:, :2] - P[:-2, :2], P[1, :2] - P[0, :2], P[-1, :2] - P[-2, :2]
    return t / (np.hypot(t[:, 0], t[:, 1])[:, None] + 1e-9)


@lru_cache(400)
def plate(words, size):
    """A small dark plate with a distance on it: blue, green, red, how much it covers"""
    wide, high = cv2.getTextSize((ui.W, ui.H), words, (0, 0), ui.SANS, size, 700)[2] + 14, int(1.44 * size)
    q = np.zeros((high, wide, 3), np.uint8)
    ui.text(q, words, wide / 2, 0.5 * high + 0.36 * size, size, WHITE, 700, "center")
    m = q[:, :, :1].astype(float) / 255
    return np.dstack([ui.NIGHT + m * (255 - np.array(ui.NIGHT)), 205 + 50 * m]).round().astype(np.uint8)


def front(P):
    """The first piece of a line that lies in front of the camera: from, to"""
    there = P[:, 0] > 0.4
    i = int(np.argmax(there))
    there = there[i:]
    return (i, i + (len(there) if there.all() else int(np.argmin(there)))) if there[0] else (0, 0)


class Look:
    """The paint of one camera picture. It is worked out once for every new picture and only laid on the image while the same one is shown"""

    def __init__(self):
        self.h, self.w = ui.H - TOP, ui.W
        self.blank = np.full((self.h, self.w, 4), (255, 255, 255, 0), np.uint8)      # blue, green, red, how much it covers
        self.sheet, self.color, self.cover = self.blank.copy(), self.blank[:, :, :3].copy(), self.blank[:, :, 3].copy()      # always the same memory: new memory for every picture would cost more than the painting
        self.a, self.b = (np.zeros((self.h, self.w), np.float32) for _ in range(2))
        self.up = np.repeat((np.clip(np.arange(self.h) / FADE, 0, 1) ** 1.2 / 255).astype(np.float32)[:, None], self.w, 1)
        self.of, self.empty, self.marks, self.way, self.old = None, True, [], 0.0, None
        self.near, self.rows = {}, (0, 0)                              # how close the car is to each edge, 0 to 1; the walls fill these rows
        self.small = np.zeros((self.h // 2, self.w // 2, 4), np.uint8)      # the walls are painted at half the size: a quarter of the work, and it makes their steps smooth
        self.clear = np.full_like(self.small, 255)
        self.clear[:, :, 3] = 0
        self.walls, self.much, self.rest = np.zeros((self.h, self.w, 3), np.uint8), *(np.zeros((self.h, self.w), np.float32) for _ in range(2))
        self.rise = np.repeat((np.clip(np.arange(self.h // 2) / 4, 0, 1) / 255).astype(np.float32)[:, None], self.w // 2, 1)

    def draw(self, img, seen):
        """The paint over the picture"""
        if not isinstance(seen, dict):
            return img
        if seen is not self.of:
            self.of = seen
            self.paint(seen)
        if not self.empty:
            part = img[TOP:]
            cv2.blendLinear(self.color, part, self.a, self.b, dst=part)
        a, b = self.rows
        if b > a:
            part = img[TOP + a:TOP + b]
            cv2.blendLinear(self.walls[a:b], part, self.much[a:b], self.rest[a:b], dst=part)
        return img

    def paint(self, seen):
        """Works out the paint of a new picture"""
        self.empty, self.rows = True, (0, 0)
        q = numbers(seen.get("lens"), 7)
        self.lens = q if q and 50 < q[0] < 5000 and 0.05 < q[1] < 1.5 and 0.5 < q[6] < 50 and abs(q[4]) < 0.5 else sim.LENS
        self.marks = self.found(seen.get("marks"), self.lens)
        pose = numbers(seen.get("pose"), 3)
        if pose is None and not self.marks:
            return
        np.copyto(self.sheet, self.blank)
        if pose is not None:
            self.road(seen, pose)
        self.frames()
        if not self.empty:
            cv2.cvtColor(self.sheet, cv2.COLOR_BGRA2BGR, dst=self.color)
            cv2.extractChannel(self.sheet, 3, dst=self.cover)
            cv2.multiply(self.cover, self.up, dst=self.a, dtype=cv2.CV_32F)
            cv2.addWeighted(self.a, -1.0, self.a, 0.0, 1.0, dst=self.b)

    def road(self, seen, pose):
        """The planned path and the edges"""
        self.way += min(math.hypot(pose[0] - self.old[0], pose[1] - self.old[1]), 10.0) if self.old else 0.0
        self.old, closed, edges = pose, seen.get("closed") is True, seen.get("edges")
        self.carpet(points(seen.get("plan"), 3), pose, closed)
        edges = [points(E) for E in edges] if isinstance(edges, (list, tuple)) else []
        lines = [None if E is None else self.line(E, pose, closed) for E in edges]
        self.edges(lines)
        runs = [q for n, E in enumerate(edges[:4]) for q in self.wall(n, E, lines[n], closed)]
        if runs:
            self.build(runs)

    # ---- shapes on the floor
    def corners(self, a, b):
        """Points on the floor -> places in the painted part of the picture, 1/16 pixels"""
        u, v = project(np.maximum(a, 0.4), b, self.lens)
        Q = np.empty((*u.shape, 2))
        Q[..., 0], Q[..., 1] = 32 * u + 0.5, 32 * v - 16 * TOP + 0.5
        return np.floor(np.maximum(np.minimum(Q, 128000), -128000)).astype(np.int32)

    def fill(self, shapes, color, alpha, smooth=cv2.LINE_AA):
        """Shapes in one colour"""
        if len(shapes):
            cv2.fillPoly(self.sheet, shapes, (*color, alpha), smooth, 4)
            self.empty = False

    def sides(self, P, *halves):
        """The two sides of bands along P, so many cm to each side: [(left, right)]"""
        t, w = way_of(P), np.array([q for h in halves for q in (h, -h)])[:, None]
        Q = self.corners(P[:, 0] - t[:, 1] * w, P[:, 1] + t[:, 0] * w)
        return list(zip(Q[0::2], Q[1::2]))

    def carpet(self, plan, pose, closed):
        """The planned path: as wide as the car, coloured by its speed, with arrows"""
        got = None if plan is None else ahead(before(plan, pose), closed)
        P = None if got is None else even(got[0])
        if P is None:
            return
        i, j = front(P)
        if j - i < 2:
            return
        s, P = SPOTS[i:j], P[i:j]
        top = min(max(float(np.sort(plan[:, 2])[len(plan) * 9 // 10]), TOPS[0]), TOPS[1]) if closed else TOPS[1]
        speed = pace(P[:, 2], top)
        shade = np.where(s[:-1] < 26, np.round(speed[:-1] * SHADES), np.round(speed[:-1] * 2) * (SHADES // 2)).astype(int)      # one piece for every shade; far away there are fewer
        cuts = [0, *(np.nonzero(shade[1:] != shade[:-1])[0] + 1).tolist(), len(shade)]
        (L, R), (l, r) = self.sides(P, HALF, HALF - RIM)
        band = lambda A, B, a, b: np.concatenate([A[a:b + 1], B[a:b + 1][::-1]])
        for a, b in zip(cuts[:-1], cuts[1:]):
            self.fill([band(l, r, a, b)], TABLE[shade[a]], 158, cv2.LINE_8)      # its rough sides are covered by the rim
            self.fill([band(L, l, a, b), band(r, R, a, b)], RIMS[shade[a]], 240)
        lap = float(np.hypot(plan[1:, 0] - plan[:-1, 0], plan[1:, 1] - plan[:-1, 1]).sum() + math.hypot(plan[0, 0] - plan[-1, 0], plan[0, 1] - plan[-1, 1])) if closed else None
        self.put_arrows(P, s, arrows(speed, s, got[1], lap) if closed else arrows(speed, s, self.way + float(got[0][0, 0])))

    def put_arrows(self, P, s, where):
        """White arrows that lie on the carpet and point the way"""
        if not where:
            return
        at = np.array([q[0] for q in where])[:, None] + np.array([0.0, -WING * 0.75, -WING * 0.75 - LONG, -LONG, -WING * 0.75 - LONG, -WING * 0.75])      # nose, wings, back
        side, t = np.array([0.0, WING, WING, 0.0, -WING, -WING]), way_of(P)
        x, y, tx, ty = (np.interp(at, s, q) for q in (P[:, 0], P[:, 1], t[:, 0], t[:, 1]))
        a, b = x - ty * side, y + tx * side
        Q = self.corners(a, b)
        Q = Q[(a.min(1) > 0.4) & (at.min(1) >= s[0]) & (Q[:, :, 1].max(1) > 0)]
        low = np.zeros_like(Q)
        low[:, :, 1] = np.ptp(Q[:, :, 1], axis=1)[:, None] // 9         # a small shadow: white on yellow needs it
        self.fill(list(Q + low), INK, 185)
        self.fill(list(Q), WHITE, 250)

    def line(self, E, pose, closed):
        """One edge of the road from the car on: (how near it comes to the camera, [(its points, cm of the whole edge at the first of them)] a new piece after every hole), or None"""
        got = ahead(before(E, pose), closed)
        if got is None:
            return None
        P, first = got
        d = np.hypot(P[1:, 0] - P[:-1, 0], P[1:, 1] - P[:-1, 1])
        s, cut, out = np.concatenate([[0.0], np.cumsum(d)]), np.nonzero(d > 8.0)[0] + 1, []      # holes: there it knows nothing
        for a, b in zip([0, *cut], [*cut, len(P)]):
            q = P[a:b].copy()
            for _ in range(2):
                if len(q) > 4:
                    q[1:-1] = 0.25 * q[:-2] + 0.5 * q[1:-1] + 0.25 * q[2:]
            q = even(q) if len(q) > 1 else None
            if q is not None:
                out.append((q, first + float(s[a])))
        return float(np.hypot(P[:, 0], P[:, 1]).min()), out, float(P[0, 0])

    def edges(self, lines):
        """Thin white lines where the program believes the edges of the road are, with a dark seam: seen on white paper too"""
        dark, white = [], []
        for got in lines:
            for P, _ in got[1] if got else ():
                i, j = front(P)
                if j - i > 1:
                    for (L, R), to in zip(self.sides(P[i:j], LINE, LINE / 2), (dark, white)):
                        to.append(np.concatenate([L, R[::-1]]))
        for shapes, color, alpha in ((dark, INK, 90), (white, WHITE, 240)):
            for q in shapes:                                        # one by one: where two cross, both stay
                self.fill([q], color, alpha)

    # ---- the walls on the edges
    def wall(self, n, E, got, closed):
        """A see-through wall of red and white blocks on one edge of the road: its pieces, the farthest first"""
        if got is None:
            self.near.pop(n, None)
            return []
        gap = got[0] - HALF
        want = min(max((GAP[1] - gap) / (GAP[1] - GAP[0]), 0.0), 1.0)
        near = self.near[n] = self.near.get(n, want) + 0.3 * (want - self.near.get(n, want))      # it brightens within some pictures, it does not flicker
        lap = float(np.hypot(E[1:, 0] - E[:-1, 0], E[1:, 1] - E[:-1, 1]).sum() + math.hypot(E[0, 0] - E[-1, 0], E[0, 1] - E[-1, 1])) if closed else 0.0
        block = lap / (2 * max(round(lap / BLOCK / 2), 1)) if closed else BLOCK      # a lap has an even number of blocks: red and white in turn all the way round
        more = 0.0 if closed or not got[1] else self.way + got[2] - got[1][0][1]      # an open road is counted from where the car began
        runs = [q for P, first in got[1] if block > 0.5 for q in self.blocks(P, first + more, block, min(HIGH * (1 + HIGHER * near), 0.85 * self.lens[6]))]
        return [(Q, red, near) for Q, red in runs[::-1][-3:]]        # more than three pieces of one wall are never of use

    def blocks(self, P, first, block, high):
        """The blocks that stand on a line: [(places in the picture: steps of the height x points along the road x 2, is the first one red)], a new piece wherever the wall turns back in the picture"""
        i, j = front(P)
        if j - i < 2:
            return []
        s, P = SPOTS[i:j], P[i:j]
        k, m = math.floor((first + s[0]) / block) - 1, math.ceil((first + s[-1]) / block) + 1
        x = (k + np.arange(3 * (m - k) + 1) / 3) * block - first
        u = BANDS[:, None]
        at = np.clip(x + POINT * (1 - np.abs(2 * u - 1)), s[0], s[-1])
        v, w = project(np.interp(at, s, P[:, 0]), np.interp(at, s, P[:, 1]), (*self.lens[:6], self.lens[6] - u * high, *self.lens[7:]))      # higher up on the wall = as if the camera were so much lower
        Q = np.floor(np.clip(np.stack([16 * v + 0.25, 16 * w - 8 * TOP + 0.25], 2), -64000, 64000)).astype(np.int32)      # in 1/16 of the pixels of a sheet of half the size
        way = Q[0, 3::3, 0] - Q[0, :-3:3, 0]
        there = np.nonzero(way)[0]
        if not len(there):
            return []
        turns = [0, *(there[1:][np.diff(np.sign(way[there])) != 0]).tolist(), len(way)]
        return [(Q[:, 3 * a:3 * b + 1], (k + a) % 2 != 0) for a, b in zip(turns[:-1], turns[1:]) if b > a]

    def build(self, runs):
        """Paints the walls: every step of their height, the highest and faintest first"""
        high, wide, low, up = self.h // 2, self.w // 2, self.h // 2, 0
        np.copyto(self.small, self.clear)
        for Q, red, near in runs:
            X = np.stack([Q[:, :-3:3], Q[:, 1:-2:3], Q[:, 2:-1:3], Q[:, 3::3]], 2)      # steps of the height x blocks x four points along the road
            least, most = X.min((0, 2)), X.max((0, 2))
            see = np.nonzero((most[:, 0] >= 0) & (least[:, 0] < 16 * wide) & (most[:, 1] >= 0) & (least[:, 1] < 16 * high))[0]
            if not len(see):
                continue
            low, up = min(low, int(least[see, 1].min()) // 16 - 1), max(up, int(most[see, 1].max()) // 16 + 2)
            X, odd = X[:, see], (see + red) % 2 == 1
            cover, shine = ([(1 - near) * p + near * q for p, q in zip(*w)] for w in ((CALM, CLOSE), (SHINE, SHINES)))
            for j in range(len(BANDS) - 1, 0, -1):
                u = (BANDS[j] + BANDS[j - 1]) / 2
                light, alpha = float(np.interp(u, AT, shine)), 255 * float(np.interp(u, AT, cover))
                S = np.concatenate([X[j], X[j - 1][:, ::-1]], 1)
                for color, mine in zip(BLOCKS + light * (255 - BLOCKS), (S[~odd], S[odd])):
                    if len(mine):
                        cv2.fillPoly(self.small, list(mine), (*color.tolist(), alpha), cv2.LINE_8, 4)
        low, up = max(low, 0), min(up, high)
        if up - low < 2:
            return
        part, size = self.small[low:up], (self.w, 2 * (up - low))
        much = cv2.multiply(cv2.extractChannel(part, 3), self.rise[low:up], dtype=cv2.CV_32F)
        self.rows = a, b = 2 * low, 2 * up
        cv2.resize(cv2.cvtColor(part, cv2.COLOR_BGRA2BGR), size, dst=self.walls[a:b], interpolation=cv2.INTER_LINEAR)
        cv2.resize(much, size, dst=self.much[a:b], interpolation=cv2.INTER_LINEAR)
        cv2.addWeighted(self.much[a:b], -1.0, self.much[a:b], 0.0, 1.0, dst=self.rest[a:b])

    # ---- the dashes it has found
    def found(self, marks, lens):
        """[(column, row, cm from the camera)] in the big picture, the nearest first"""
        M = table(marks)
        a, b = floor(M[:, 0], M[:, 1], lens)
        ok = (2 * M[:, 1] > TOP + 4) & np.isfinite(a) & (np.abs(M[:, 0] - 320) < 320) & (M[:, 1] < 360)
        d = np.hypot(a, b)[ok]
        return [(2 * u, 2 * v, r) for (u, v), r in sorted(zip(M[ok].tolist(), d.tolist()), key=lambda q: q[1])]

    def frames(self):
        """White corners round every dash, the nearest three with their distance"""
        full, shapes = [], []                                       # full: these places are taken (left, top, right, bottom)
        see = [q for q in self.marks if not (any(math.hypot(q[0] - a, q[1] - b) < r for a, b, r in COVERED) or q[1] > BUTTONS and 325 < q[0] < 955)]
        for x, y, d in see:
            r = max(11.0, min(44.0, 290.0 / max(d, 4.0)))
            w, h = 1.3 * r, 0.85 * r
            full.append((x - w, y - h, x + w, y + h))
            shapes.append(CORNERS * (w, h) + THICK * (3.0 if r > 20 else 2.2) + (x, y - TOP))
        for (x, y, d), (left, _, right, _) in zip(see[:3], full[:3]):
            self.distance("%d cm" % round(d), left, right, y, 20 if d < 14 else 17, full)
        if shapes:
            Q = np.stack(shapes)
            self.fill(np.round((Q + SEAM) * 16).astype(np.int32).reshape(-1, 6, 2), INK, 200)
            self.fill(np.round(Q * 16).astype(np.int32).reshape(-1, 6, 2), WHITE, 255)

    def distance(self, words, left, right, y, size, full):
        """A small dark plate beside the frame, where neither an instrument nor another frame or plate is. No room: no plate"""
        q = plate(words, size)
        high, wide = q.shape[:2]
        for x in (right + 8, left - 8 - wide):
            x, top = int(x), int(y - high / 2)
            if 330 < x and x + wide < 1005 and TOP <= top and y < 655 and not any(x < c + 3 and a - 3 < x + wide and top < e + 2 and b - 2 < top + high for a, b, c, e in full):
                self.sheet[top - TOP:top - TOP + high, x:x + wide] = q
                full.append((x, top, x + wide, top + high))
                return
