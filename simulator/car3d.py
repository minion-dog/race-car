"""The board and the yellow car seen from behind or from above.

Scene(board).draw(car, view, ...) -> 1280 x 720 picture.   board = object with mid, left, right (n, 2) in cm, dash (m, 4: x, y, heading, length) and paper = colour BGR of the board
  car   dict x, y (cm, middle of the rear axle), th (rad), steer (-1 left to 1 right), v (cm/s), back (True while it drives backwards)
  view  "behind" (a camera flying behind and above the car, like in a racing game) or "above" (the whole board, the car small on it)
  trail (n, 2) the way it has driven, or None      plan (n, 2) the path the program has planned, or None
  start (x, y, heading) the place of the car when the race began: the start and finish line is 7 cm further, at its nose; None = its place in the first picture

It looks like the real place: a paper board on the light floor of a quiet room.
How a picture from behind is made: the room (a strip all around, prepared once), then floor, paper, lines and the driven way as flat shapes in perspective,
then the light of the room and the shadow of the car (a small picture made four times larger: so it is soft), then the car on top."""
import math
import time

import cv2
import numpy as np

from car_model3d import Car, Eye

W, H = 1280, 720
FOCUS, DOWN, BACK, HIGH = 720.0, 0.2554, 14.4, 9.4                     # the flying camera: focal length (pixels), how far it looks down (rad), so far behind the middle of the car and so high (cm)
SKYLINE, WIDE = 172, 860                                               # picture row of the horizon (it follows from FOCUS and DOWN); columns of the sky for every rad
LONG = 330                                                             # of the driven way so many points are shown from behind (1.2 cm each)
PANELS = ((0, 0, 290, 158), (480, 0, 800, 74), (238, 520, 325, H), (325, 674, 955, H))       # where instruments (hud.py) and buttons lie, there is no road in the view from above: left, top, right, bottom
ROUND = ((1141, 135, 122), (1128, 602, 142), (133, 612, 112))                                  # and the round ones: middle, radius
FLOOR, SEAM, INK, FOOT = (190, 197, 201), (172, 179, 184), (42, 36, 33), (184, 190, 194)         # the floor, the joints between its tiles, the lines on the paper, the foot of the wall
WAY, PLAN, SUN = (196, 112, 34), (24, 104, 226), np.array([-1.5, -1.0])                          # the driven way (blue, a whole line), the planned path (orange, only dashes); so far the light of the windows moves a shadow (cm)
_ready = {}                                                            # room, car and lamps: the same for all boards, made once


def once(name, make):
    """What make() gives, made only the first time"""
    if name not in _ready:
        _ready[name] = make()
    return _ready[name]


def room():
    """The room all around as one sees it from just above the floor: the lower part of light walls with windows, desks, a door, cupboards. Soft, because it is far away.
    One column = one step to the right, its first part again at the end"""
    n, h = int(2 * math.pi * WIDE), SKYLINE
    img = np.zeros((h, n, 3), np.float32)
    row = lambda z: int(round(h - (z - HIGH) * 1.44))                     # the walls are 5 m away: height above the floor in cm -> row
    box = lambda x, wide, low, high, color: cv2.rectangle(img, (int(x), row(high)), (int(x + wide), row(low)), color, -1)
    for k, bright in enumerate((1.0, 0.965, 0.94, 0.98)):                 # four walls, not equally bright
        img[:, k * n // 4:(k + 1) * n // 4] = np.float32((219, 224, 226)) * bright * np.linspace(1.02, 0.94, h)[:, None, None]
    for x in (90, 470, 850):                                              # windows with a sill, a radiator under the middle one
        box(x, 330, 88, 200, (206, 211, 214))
        box(x + 12, 146, 94, 200, (255, 253, 250))
        box(x + 172, 146, 94, 200, (255, 253, 250))
        box(x - 8, 346, 84, 88, (236, 238, 239))
    for x in range(500, 770, 13):
        box(x, 8, 14, 66, (232, 234, 236))
    for x in (1440, 1990, 4180, 4720):                                    # desks: top, legs, a white block of drawers, a chair
        box(x + 20, 440, 8, 68, (196, 201, 204))
        box(x, 480, 70, 74, (158, 184, 202))
        for leg in (6, 468):
            box(x + leg, 7, 8, 70, (132, 136, 140))
        box(x + 330, 110, 10, 66, (226, 229, 231))
        for z in (28, 47):
            box(x + 330, 110, z, z + 1, (176, 181, 185))
        box(x + 120, 92, 42, 48, (104, 98, 92))
        box(x + 126, 80, 56, 92, (112, 106, 100))
        box(x + 160, 9, 12, 42, (118, 114, 110))
        box(x + 128, 74, 9, 13, (110, 106, 102))
    box(2820, 176, 8, 200, (214, 218, 220))                               # a door in its frame
    box(2832, 152, 8, 200, (150, 172, 188))
    box(3150, 520, 92, 200, (240, 242, 243))                              # a white board on the wall
    box(3144, 532, 90, 92, (170, 175, 178))
    for x in (3760, 3890):                                                # two cupboards
        box(x, 124, 8, 118, (206, 212, 216))
        box(x + 60, 2, 10, 116, (168, 174, 179))
    box(3330, 74, 8, 44, (122, 158, 186))                                 # a cardboard box, a bin
    box(5290, 48, 8, 38, (122, 122, 124))
    img[row(16):] = img[row(16):] * 0.35 + np.float32((150, 156, 161)) * 0.65      # the skirting board
    img = cv2.GaussianBlur(np.hstack([img, img[:, :W]]), (0, 0), 4.5)
    return np.clip(img + np.random.default_rng(8).normal(0, 0.8, img.shape[:2])[..., None], 0, 255).astype(np.uint8)


def lamp(size, color):
    """A small round light, black around it: it is added to the picture"""
    y, x = np.mgrid[-1:1:size * 1j, -1:1:size * 1j]
    r = np.exp(-(x * x + y * y) * 9) * 0.4 + np.exp(-(x * x + y * y) * 60)
    r *= np.clip(1.6 * (1 - np.maximum(np.abs(x), np.abs(y))), 0, 1)
    return np.clip(r[:, :, None] * color, 0, 255).astype(np.uint8)


def add_light(img, light, x, y):
    """Adds a lamp at the place x, y of the picture"""
    n = light.shape[0]
    x0, y0 = int(round(x)) - n // 2, int(round(y)) - n // 2
    a, b, c, d = max(x0, 0), max(y0, 0), min(x0 + n, img.shape[1]), min(y0 + n, img.shape[0])
    if c > a and d > b:
        q = img[b:d, a:c]
        cv2.add(light[b - y0:d - y0, a - x0:c - x0], q, dst=q)


def pieces(good):
    """First and last + 1 of every run of True"""
    e = np.flatnonzero(np.diff(np.concatenate([[0], good.astype(np.int8), [0]])))
    return zip(e[::2].tolist(), e[1::2].tolist())


def thinned(p, step, numbers=False):
    """Only about one point for every step of the way (the last one always stays); or only their numbers"""
    s = np.cumsum(np.hypot(*np.diff(p, axis=0).T)) // step
    k = np.unique(np.concatenate([[0], np.flatnonzero(np.diff(s, prepend=0)) + 1, [len(p) - 1]]))
    return k if numbers else p[k]


def unlooped(p, reach):
    """A closed line without its small loops: where it crosses itself within so many points, the points between are cut out"""
    a, r, found = p, np.roll(p, -1, 0) - p, []
    cross = lambda u, v: u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    for k in range(2, min(reach, len(p) // 3)):
        c, s = np.roll(p, -k, 0) - a, np.roll(r, -k, 0)
        n = cross(r, s)
        n = np.where(np.abs(n) < 1e-9, np.inf, n)
        t, u = cross(c, s) / n, cross(c, r) / n
        for i in np.flatnonzero((t > 0) & (t < 1) & (u > 0) & (u < 1) & np.isfinite(n)):
            found.append((k, int(i), a[i] + t[i] * r[i]))
    p, keep = p.copy(), np.ones(len(p), bool)
    for k, i, place in sorted(found, key=lambda q: -q[0]):
        loop = np.arange(i + 1, i + k + 1) % len(p)
        if keep[loop].all():
            keep[loop[:-1]], p[loop[-1]] = False, place
    return p[keep]


def points(way):
    """A way as an array (n, 2) without holes, or None when there is nothing to draw"""
    if way is None:
        return None
    try:
        p = np.asarray(way, float)
    except (TypeError, ValueError):
        return None
    if p.ndim != 2 or p.shape[1] < 2:
        return None
    p = p[(np.abs(p[:, 0]) < 1e5) & (np.abs(p[:, 1]) < 1e5), :2]                             # NaN is not smaller either
    return p if len(p) > 1 else None


def number(car, key, other=0.0):
    """A number of the car, or the other one when it is missing"""
    v = car.get(key)
    return float(v) if v is not None and np.isfinite(v) else other


def turned(a):
    """An angle between -pi and pi"""
    return (a + math.pi) % (2 * math.pi) - math.pi


def shift4(p):
    """Places in the picture -> whole 1/16 pixels, as cv2 wants them"""
    return np.round(np.clip(p, -20000, 20000) * 16).astype(np.int32)


class Scene:
    """One board with everything that stays the same in all pictures of it, and the flying camera"""

    def __init__(self, board):
        self.mid, left, right = (np.asarray(q, float)[:, :2] for q in (board.mid, board.left, board.right))
        step = np.roll(self.mid, -3, 0) - np.roll(self.mid, 3, 0)
        self.way, self.step = np.arctan2(step[:, 1], step[:, 0]), max(float(np.hypot(*(np.roll(self.mid, -1, 0) - self.mid).T).mean()), 1e-3)
        self.lines = [self.solid(left), self.solid(right)]
        d = np.asarray(getattr(board, "dash", ()), float)
        d = d if d.ndim == 2 and d.shape[1] >= 4 else np.zeros((0, 4))
        c, s = np.cos(d[:, 2]), np.sin(d[:, 2])
        along, side = np.column_stack([c, s]) * d[:, 3:4] / 2, np.column_stack([-s, c]) * 0.26
        self.dash = np.stack([d[:, :2] - along - side, d[:, :2] + along - side, d[:, :2] + along + side, d[:, :2] - along + side], 1)
        both = np.vstack([left, right])
        lo, hi = both.min(0) - 3, both.max(0) + 3
        size = np.ravel(getattr(board, "size", (0, 0)))
        if size.size == 2 and np.all(size > 0):
            lo, hi = np.minimum(lo, 0), np.maximum(hi, size)
        self.lo, self.hi = lo, hi
        self.paper = np.array([lo, (hi[0], lo[1]), hi, (lo[0], hi[1])])
        self.color = tuple(int(v) for v in getattr(board, "paper", (235, 235, 235)))
        g0, g1, wide = lo - 480, hi + 480, 60.0                                          # the tiles of the floor
        xs, ys = np.arange(g0[0], g1[0], wide), np.arange(g0[1], g1[1], wide)
        self.grid = np.array([((x, g0[1]), (x, g1[1])) for x in xs] + [((g0[0], y), (g1[0], y)) for y in ys])
        self.car, self.first, self.start, self.at, self.last = once("car", Car), None, None, None, (np.nan, np.nan)
        self.lights()
        self.board_picture = self.table()

    def solid(self, p):
        """A closed solid line as its two edges, 0.34 cm apart, without the little loops that the map files have in very tight bends, and a little smoothed (over 1 cm)"""
        p = unlooped(p, int(40 / self.step))
        k = np.exp(-0.5 * (np.arange(-6, 7) * self.step / 0.8) ** 2)
        p = sum(w * np.roll(p, i, 0) for i, w in zip(range(-6, 7), k / k.sum()))
        t = np.roll(p, -1, 0) - np.roll(p, 1, 0)
        n = np.column_stack([-t[:, 1], t[:, 0]]) / (np.hypot(*t.T)[:, None] + 1e-9) * 0.17
        return np.stack([np.vstack([p + k * n, p[:1] + k * n[:1]]) for k in (-1, 1)])

    # ---- the light of the room, for every pixel under the horizon
    def lights(self):
        """How much light falls on the ground (a little more round the car), and how much the floor far away looks like the foot of the wall"""
        def make():
            v, u = np.mgrid[SKYLINE + 2:H:4, 2:W:4].astype(float)
            q = (v - H / 2) / FOCUS
            k = HIGH / (math.sin(DOWN) + math.cos(DOWN) * q)
            ahead, side = k * (math.cos(DOWN) - math.sin(DOWN) * q), k * (u - W / 2) / FOCUS
            light = 0.90 + 0.10 * np.exp(-((ahead - 22) / 60) ** 2 - (side / 45) ** 2)
            far = 1 - np.exp(-(np.maximum(ahead - 70, 0) / 620) ** 1.5)
            large = lambda q: cv2.resize(np.clip(q, 0, 255).astype(np.uint8), (W, H - SKYLINE), interpolation=cv2.INTER_LINEAR)
            return large(np.repeat((255 * light * (1 - far))[:, :, None], 3, 2)), large(far[:, :, None] * FOOT)
        self.light, self.far = once("light", make)
        self.blank = np.full((H, W, 3), FLOOR, np.uint8)
        self.strip, self.red_light = once("room", room), once("red", lambda: [lamp(96, np.array((40, 30, 200)) * q) for q in np.linspace(0.12, 1, 9)])

    # ---- the way of the car over the pictures
    def follow(self, x, y, th, v, back):
        """The flying camera is pulled along by the way of the car, not by the clock: it stands still when the car stands, and faster playing changes nothing"""
        now, p = time.perf_counter(), np.array([x, y])
        bend = self.into_the_bend(p, th)
        if self.at is None or np.hypot(*(p - self.at)) > 25:
            self.at, self.aim, self.look, self.turn, self.fast, self.roll, self.slow, self.when, self.red = p, th + 0.5 * bend, th + 0.5 * bend, 0.3 * bend, 0.0, 0.0, v, now, 0.0
        way, dt = float(np.hypot(*(p - self.at))), min(max(now - self.when, 0.0), 0.2)
        self.at, self.when = p, now
        self.aim += (1 - math.exp(-way / 4.0)) * turned(th + 0.5 * bend - self.aim)      # twice one after the other: the camera never turns with a jerk
        self.look += (1 - math.exp(-way / 4.0)) * (self.aim - self.look)
        self.turn += (1 - math.exp(-way / 12.0)) * (0.3 * bend - self.turn)
        self.fast += (1 - math.exp(-dt / 0.6)) * (min(abs(v) / 90, 1.0) - self.fast)
        self.roll += (-way if back else way) / 0.6
        brakes = back or (self.slow > 8 and abs(v) < 0.88 * self.slow)
        self.slow += (1 - math.exp(-dt / 0.25)) * (abs(v) - self.slow)
        self.red += (1 - math.exp(-dt / (0.03 if brakes else 0.12))) * (float(brakes) - self.red)

    def into_the_bend(self, p, th):
        """Where the road goes that comes, against the direction of the car (rad): the camera flies round the car a little and looks there"""
        d = np.hypot(*(self.mid - p).T)
        i = int(np.argmin(d + 6 * (1 - np.abs(np.cos(self.way - th)))))
        if d[i] > 9:
            return 0.0
        go = int(round(20 / self.step)) * (1 if math.cos(self.way[i] - th) > 0 else -1)
        q = self.mid[(i + go) % len(self.mid)] - p
        return float(np.clip(turned(math.atan2(q[1], q[0]) - th), -0.8, 0.8))

    def draw(self, car, view="behind", trail=None, plan=None, start=None):
        """A new picture (what everything means is at the top of this file). Missing or unusable values do no harm"""
        x, y, th = number(car, "x"), number(car, "y"), number(car, "th")
        steer, v, back = min(max(number(car, "steer"), -1), 1), number(car, "v"), bool(car.get("back"))
        if self.first is None:
            self.first = (x, y, th)
        self.follow(x, y, th, v, back or v < -1)
        if start is None or len(start) < 3 or None in tuple(start[:3]) or not np.all(np.abs(start[:3]) < 1e5):
            start = self.first
        start = tuple(float(q) for q in start[:3])
        if start != self.start:
            self.start, self.line_at, self.last = start, self.across(*start), (np.nan, np.nan)
        return (self.above if view == "above" else self.behind)(x, y, th, steer, points(trail), points(plan))

    def sky(self, x, y, th, rows):
        """What the car's own camera sees of the room: the upper rows of its picture; the lowest 70 are the foot of the wall"""
        k, out = int(round(-th * WIDE)) % (self.strip.shape[1] - W), np.full((rows, W, 3), FOOT, np.uint8)
        out[:rows - 70] = cv2.resize(self.strip[:, k:k + W], (W, rows - 70), interpolation=cv2.INTER_LINEAR)
        return out

    # ---- from behind
    def behind(self, x, y, th, steer, trail, plan):
        """The picture of the flying camera"""
        mx, my = x + 2.2 * math.cos(th), y + 2.2 * math.sin(th)
        far = (BACK + 2.0 * self.fast) / math.cos(self.turn)                               # the car stays equally large when the camera turns
        eye = Eye(mx - far * math.cos(self.look), my - far * math.sin(self.look), HIGH, self.look + self.turn, DOWN, FOCUS)
        out = self.blank.copy()
        k = int(round(-eye.yaw * WIDE)) % (self.strip.shape[1] - W)
        out[:SKYLINE] = self.strip[:, k:k + W]
        ground = out[SKYLINE:]
        self.flat(out, eye)
        if trail is not None:
            for one in self.stretches(eye, trail):
                self.line(out, eye, one, WAY, 0.30)
        if plan is not None:
            for one in self.stretches(eye, plan):
                self.line(out, eye, one, PLAN, 0.26, True)
        cv2.multiply(ground, self.light, dst=ground, scale=1 / 255)
        cv2.add(ground, self.far, dst=ground)
        self.shadow(ground, eye, x, y, th)
        # flag and car, the farther one first
        ahead = eye.see(np.array([self.line_at[0], (mx, my)]))[1]
        if ahead[0] > ahead[1]:
            self.flag(out, eye)
        for u, w in self.car.draw(out, eye, x, y, th, steer, self.roll, self.red):
            add_light(out, self.red_light[int(round(8 * self.red))], u, w)
        if ahead[0] <= ahead[1]:
            self.flag(out, eye)
        return out

    def shadow(self, ground, eye, x, y, th):
        """The shadow of the car: dark where it nearly touches the paper, and a wide soft one away from the windows"""
        small, (h, w) = Eye(*eye.at, eye.yaw, DOWN, FOCUS / 4, W / 8, H / 8 - SKYLINE / 4), ((H - SKYLINE) // 4, W // 4)
        wide, near = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
        for img, much, more, way in ((wide, 125, 0.25, SUN), (near, 175, -0.05, 0.15 * SUN)):
            a, b, c = -0.95 - more, 5.75 + more, 1.5 + more
            cv2.fillConvexPoly(img, np.round(np.clip(small.see(self.spot(x, y, th, ((a, -c), (b, -c), (b + 0.3, 0), (b, c), (a, c))) + way)[0], -2000, 2000) * 16).astype(np.int32), much, cv2.LINE_AA, 4)
        dark = cv2.max(cv2.blur(cv2.blur(wide, (9, 9)), (7, 7)), cv2.blur(cv2.blur(near, (3, 3)), (3, 3)))
        p, q, n, m = cv2.boundingRect(dark)
        if n and m:                                                                        # only this piece of the picture gets darker
            part = ground[4 * q:4 * (q + m), 4 * p:4 * (p + n)]
            cv2.multiply(part, cv2.cvtColor(cv2.resize(255 - dark[q:q + m, p:p + n], (part.shape[1], part.shape[0]), interpolation=cv2.INTER_LINEAR), cv2.COLOR_GRAY2BGR), dst=part, scale=1 / 255)

    @staticmethod
    def spot(x, y, th, q):
        """Points in the car's system -> on the board"""
        q, c, s = np.asarray(q, float), math.cos(th), math.sin(th)
        return np.column_stack([x + c * q[:, 0] - s * q[:, 1], y + s * q[:, 0] + c * q[:, 1]])

    @staticmethod
    def cut(p, eye):
        """The corners of the paper in the picture. What is behind the camera or far outside the picture is cut off (one edge after the other); the cuts themselves cannot be seen"""
        p = np.column_stack([p, *((p - eye.at[:2]) @ eye.turn[i, :2] - eye.at[2] * eye.turn[i, 2] for i in (0, 2))])      # x, y, to the right, ahead
        for a, b, c in ((0, 1, 4), (-1, 1.5, 0), (1, 1.5, 0)):                             # behind the camera, too far right, too far left
            f, keep = a * p[:, 2] + b * p[:, 3] - c, []
            for i in range(len(p)):
                k = (i + 1) % len(p)
                if f[i] >= 0:
                    keep.append(p[i])
                if (f[i] >= 0) != (f[k] >= 0):
                    keep.append(p[i] + (p[k] - p[i]) * f[i] / (f[i] - f[k]))
            if len(keep) < 3:
                return None
            p = np.array(keep)
        return eye.see(p[:, :2])[0]

    def flat(self, out, eye):
        """Everything that lies flat: the joints of the floor (cut where they go behind the camera), the paper with its shadow, start line, solid lines and dashes"""
        a, b = self.grid[:, 0], self.grid[:, 1]
        da, db = eye.see(a)[1], eye.see(b)[1]
        t = np.clip((5.0 - da) / np.where(np.abs(db - da) < 1e-9, 1e-9, db - da), 0, 1)[:, None]
        q0, q1 = np.where(da[:, None] < 5, a + (b - a) * t, a), np.where(db[:, None] < 5, a + (b - a) * t, b)
        ok = (da >= 5) | (db >= 5)
        q = np.stack([eye.see(q0[ok])[0], eye.see(q1[ok])[0]], 1)
        cv2.polylines(out, list(shift4(q)), False, SEAM, 1, cv2.LINE_AA, 4)
        for far, dark in ((1.3, 0.93), (0.9, 0.88), (0.5, 0.80), (0, 1)):                  # the paper lies on the floor, its shadow is small
            paper = self.cut(self.paper + far * SUN * 0.6, eye)
            if paper is not None:
                cv2.fillConvexPoly(out, shift4(paper), [dark * c for c in (FLOOR if far else self.color)], cv2.LINE_AA, 4)
        self.chequers(out, eye)
        for near, outer in self.lines:
            (p, d1), (q, d2) = eye.see(near), eye.see(outer)
            ok = (d1 > 5) & (d1 < 330) & (np.abs(p[:, 0] - W / 2) < 1100)
            shapes = [shift4(np.vstack([p[i:j], q[i:j][::-1]])) for i, j in pieces(ok) if j - i > 1]
            if shapes:
                cv2.fillPoly(out, shapes, INK, cv2.LINE_AA, 4)
        if len(self.dash):
            p, d = eye.see(self.dash.reshape(-1, 2))
            p, d = p.reshape(-1, 4, 2), d.reshape(-1, 4)
            ok = (d.min(1) > 5) & (d.min(1) < 260) & (np.abs(p[:, :, 0] - W / 2).min(1) < 700)
            if ok.any():
                cv2.fillPoly(out, list(shift4(p[ok])), INK, cv2.LINE_AA, 4)

    @staticmethod
    def stretches(eye, way):
        """The parts of a way that the camera sees: points, unit vectors across, how far ahead"""
        way = thinned(way[-4000:], 1.2)[-LONG:]
        p, far = eye.see(way)
        good, parts = (far > 6) & (far < 220) & (np.abs(p[:, 0] - W / 2) < 900), []
        good[1:] &= np.hypot(*np.diff(way, axis=0).T) < 6                                  # no line where a hand has put the car somewhere else
        for i, j in pieces(good):
            k = i + thinned(p[i:j], 5.0, True) if j - i > 1 else ()                        # far away fewer points are enough
            if len(k) > 1:
                q = way[k]
                t = np.concatenate([q[1:2] - q[:1], q[2:] - q[:-2], q[-1:] - q[-2:-1]])
                parts.append((q, np.column_stack([-t[:, 1], t[:, 0]]) / (np.hypot(t[:, 0], t[:, 1])[:, None] + 1e-9), far[k]))
        return parts

    @staticmethod
    def band(eye, stretch, half):
        """A part of a way as a band on the ground, half = half its width (cm): shapes of 24 steps each, because one shape must not cross itself"""
        way, across, _ = stretch
        side = half * across if np.ndim(half) == 0 else half[:, None] * across
        p = shift4(eye.see(np.concatenate([way - side, way + side]))[0])
        a, b = p[:len(way)], p[len(way):]
        return [np.concatenate([a[c:c + 25], b[c:c + 25][::-1]]) for c in range(0, len(way) - 1, 24)]

    def line(self, out, eye, stretch, color, wide, dashes=False):
        """A way as a line on the paper, never thinner than about a pixel"""
        half = np.maximum(wide / 2, 0.8 * stretch[2] / FOCUS)
        shapes = self.band(eye, stretch, half)
        if dashes:                                                                         # every third step of the way
            shapes = [np.concatenate([q[c:c + 2], q[len(q) - c - 2:len(q) - c]]) for q in shapes for c in range(0, len(q) // 2 - 1, 3)]
        for shape in shapes:
            cv2.fillPoly(out, [shape], color, cv2.LINE_AA, 4)

    # ---- start and finish
    def across(self, x, y, th):
        """The start line is where the nose of the car stood: its middle, direction of the road there, how far it is to both solid lines, side of the flag"""
        d = np.hypot(*(self.mid - (x + 7 * math.cos(th), y + 7 * math.sin(th))).T)
        i = int(np.argmin(d + 6 * (1 - np.abs(np.cos(self.way - th)))))
        c, a = self.mid[i], self.way[i]
        wide = [float(np.hypot(*(edges[0] - c).T).min()) for edges in self.lines]
        out = np.array([-math.sin(a), math.cos(a)])
        room = [float(np.hypot(*(self.mid - c - k * 9 * out).T).min()) for k in (1, -1)]      # the flag stands where there is no other road
        return c, a, wide, 1 if room[0] >= room[1] else -1

    def chequers(self, out, eye):
        """The start line: 10 x 3 squares across the road"""
        c, a, (left, right), _ = self.line_at
        t, n = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        side, along = np.linspace(-right, left, 11), np.linspace(-1.35, 1.35, 4)
        g = c + side[:, None, None] * n + along[None, :, None] * t
        q = np.stack([g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]], 2)                  # (10, 3, 4, 2)
        p, far = eye.see(q.reshape(-1, 2))
        if far.min() < 5:
            return
        p = shift4(p).reshape(10, 3, 4, 2)
        black = np.add.outer(np.arange(10), np.arange(3)) % 2 == 0
        cv2.fillConvexPoly(out, np.stack([p[0, 0, 0], p[-1, 0, 1], p[-1, -1, 2], p[0, -1, 3]]), (252, 250, 250), cv2.LINE_AA, 4)
        cv2.fillPoly(out, list(p[black]), (26, 18, 22), cv2.LINE_AA, 4)

    def flag(self, out, eye, big=None):
        """A chequered flag that waves on a pole beside the start line; from behind also a light arrow that points at the line, and far away all is drawn larger, so that it can be found"""
        c, a, wide, k = self.line_at
        n = np.array([-math.sin(a), math.cos(a)])
        if big is not None and abs(n @ eye.turn[1, :2]) > 0.2:
            k = 1 if n @ eye.turn[1, :2] < 0 else -1                                       # from above it stands on the upper side of the road and hides nothing
        foot = c + n * k * (wide[0 if k > 0 else 1] + 1.3)
        p, far = eye.see(np.array([foot]))
        far, t = far[0], 5.0 * time.perf_counter()
        if big is None:
            if far < 7 or far > 320 or abs(p[0, 0] - W / 2) > 900:
                return
            big = min(max(far / 45, 1.0), 4.0)
            m, side, high = np.array([*c, (0.7 + 0.25 * math.sin(t)) * big]), eye.turn[0] * 0.75 * big, np.array([0, 0, 1.3 * big])
            if far > 24:
                cv2.fillConvexPoly(out, shift4(eye.see(np.array([m, m + high - side, m + high + side]))[0]), WAY, cv2.LINE_AA, 4)
        right, up = eye.turn[0] * big * (-1 if n * k @ eye.turn[0, :2] < -0.3 else 1), -eye.turn[1] * big      # it waves away from the road
        foot = np.array([*foot, 0])
        pole, _ = eye.see(np.array([foot, foot + 6.6 * up]))
        cv2.polylines(out, [shift4(pole)], False, (96, 100, 104), max(int(round(0.16 * big * eye.f / far)), 2), cv2.LINE_AA, 4)
        i, j = np.meshgrid(np.arange(7), np.arange(5), indexing="ij")
        u, wave = i / 6 * 3.3, np.sin(2.4 * i / 6 * 3.3 - t)
        p, _ = eye.see((foot + u[..., None] * right + (6.4 - j / 4 * 2.1 + 0.06 * u * wave)[..., None] * up).reshape(-1, 3))
        p, shade = shift4(p).reshape(7, 5, 2), 0.90 + 0.10 * np.cos(2.4 * i / 6 * 3.3 - t)
        for x in range(6):
            for y in range(4):
                b = (246 if (x + y) % 2 == 0 else 34) * shade[x, y]
                cv2.fillConvexPoly(out, np.stack([p[x, y], p[x + 1, y], p[x + 1, y + 1], p[x, y + 1]]), (b, b * 0.96, b * 0.98), cv2.LINE_AA, 4)

    # ---- from above
    def over_the_board(self, lying):
        """The camera from above, as near as possible: the whole paper is in the picture, and no road lies under an instrument"""
        m, down, yaw = (self.lo + self.hi) / 2, math.radians(66), 0.0 if lying else math.pi / 2
        road, near, distant, best = np.vstack([thinned(edges[0], 4.0) for edges in self.lines]), 40.0, 3000.0, None
        for _ in range(12):
            far = (near + distant) / 2
            eye = Eye(m[0] - far * math.cos(down) * math.cos(yaw), m[1] - far * math.cos(down) * math.sin(yaw), far * math.sin(down), yaw, down, 1500)
            p, (x, y) = eye.see(self.paper)[0], eye.see(road)[0].T[:, :, None]
            lo, hi = 12 - p.min(0), (W - 12, H - 12) - p.max(0)                            # so far the picture can be moved: 11 x 11 places are tried
            u, v = (q.ravel() for q in np.meshgrid(np.linspace(lo[0], hi[0], 11), np.linspace(lo[1], hi[1], 11)))
            bad = np.full(len(u), bool(np.any(hi < lo)))
            for a, b, c, d in PANELS:
                bad |= ((x + u > a) & (x + u < c) & (y + v > b) & (y + v < d)).any(0)
            for a, b, r in ROUND:
                bad |= ((x + u - a) ** 2 + (y + v - b) ** 2 < r * r).any(0)
            if bad.all():
                near = far
            else:
                k = np.argmin(np.hypot(u - (lo[0] + hi[0]) / 2, v - (lo[1] + hi[1]) / 2) + 1e9 * bad)      # the place nearest to the middle
                eye.cx, eye.cy, distant, best = eye.cx + u[k], eye.cy + v[k], far, eye
        return best or eye

    def table(self):
        """The whole board from above with its light, drawn once. It lies on its side when it is much larger that way (the lower the camera, the larger the board)"""
        upright, lying = self.over_the_board(False), self.over_the_board(True)
        eye = self.over = lying if lying.at[2] < 0.83 * upright.at[2] else upright
        big = Eye(*eye.at, eye.yaw, math.radians(66), 2 * eye.f, 2 * eye.cx, 2 * eye.cy)
        img = np.full((2 * H, 2 * W, 3), FLOOR, np.uint8)
        q = np.stack([big.see(self.grid[:, 0])[0], big.see(self.grid[:, 1])[0]], 1)
        cv2.polylines(img, list(shift4(q)), False, SEAM, 2, cv2.LINE_AA, 4)
        paper, dark = big.see(self.paper)[0], np.zeros((H // 2, W // 2), np.uint8)
        cv2.fillConvexPoly(dark, np.round((paper + (8, 16)) / 4 * 16).astype(np.int32), 120, cv2.LINE_AA, 4)
        img = cv2.multiply(img, cv2.cvtColor(cv2.resize(255 - cv2.GaussianBlur(dark, (0, 0), 3.5), (2 * W, 2 * H)), cv2.COLOR_GRAY2BGR), scale=1 / 255)
        cv2.fillConvexPoly(img, shift4(paper), self.color, cv2.LINE_AA, 4)
        for near, outer in self.lines:
            cv2.fillPoly(img, [shift4(big.see(near)[0]), shift4(big.see(outer)[0])], INK, cv2.LINE_AA, 4)
        if len(self.dash):
            cv2.fillPoly(img, list(shift4(big.see(self.dash.reshape(-1, 2))[0]).reshape(-1, 4, 2)), INK, cv2.LINE_AA, 4)
        cv2.polylines(img, [shift4(paper)], True, (206, 211, 214), 2, cv2.LINE_AA, 4)
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        y, x = np.mgrid[-1:1:180j, -1:1:320j]
        light = np.clip(255 * (1.0 - 0.10 * (0.7 * x * x + y * y))[:, :, None] * (1.0, 1.0, 1.0), 0, 255).astype(np.uint8)
        return cv2.multiply(img, cv2.resize(light, (W, H)), scale=1 / 255)

    def above(self, x, y, th, steer, trail, plan):
        """The picture of the whole board. The car is drawn at least 44 pixels long, so that it is found on big boards too"""
        eye, out = self.over, self.driven(trail).copy()
        if plan is not None:
            self.thread(out, eye, plan, PLAN, 2)
        here, far = eye.see(np.array([[x, y]]))
        scale = eye.f / far[0]
        big = max(44 / 7 / scale, 1.0)
        half = lambda q: self.spot(x, y, th, np.array(q) * big)
        if 0 <= here[0, 0] < W and 0 <= here[0, 1] < H:
            self.shade(out, eye.see(half([(-1.2, -1.8), (6.1, -1.8), (6.1, 1.8), (-1.2, 1.8)]))[0] + (3, 5))
        self.flag(out, eye, 36 / 6.6 / scale)
        self.car.draw(out, eye, x, y, th, steer, self.roll, self.red, big)
        return out

    def driven(self, trail):
        """The board from above with start line and driven way. Every time only the new piece is added, so a long drive is as quick as a short one"""
        trail = np.zeros((0, 2)) if trail is None else trail
        known = np.flatnonzero((trail[:, 0] == self.last[0]) & (trail[:, 1] == self.last[1]))
        if not len(known):
            self.way_picture, self.last = self.board_picture.copy(), (np.nan, np.nan)
            self.chequers(self.way_picture, self.over)
        first = known[-1] if len(known) else 0
        if first < len(trail) - 1:
            self.thread(self.way_picture, self.over, trail[first:], (232, 204, 170), 6)
            self.thread(self.way_picture, self.over, trail[max(first - 40, 0):], WAY, 2)
            self.last = trail[-1].copy()
        return self.way_picture

    @staticmethod
    def shade(out, p):
        """A soft dark shape"""
        lo, hi = np.maximum(np.floor(p.min(0)).astype(int) - 8, 0), np.ceil(p.max(0)).astype(int) + 8
        q = out[lo[1]:hi[1], lo[0]:hi[0]]
        if q.size:
            m = np.zeros(q.shape[:2], np.uint8)
            cv2.fillConvexPoly(m, np.round((p - lo) * 16).astype(np.int32), 190, cv2.LINE_AA, 4)
            cv2.multiply(q, cv2.cvtColor(255 - cv2.GaussianBlur(m, (0, 0), 2.5), cv2.COLOR_GRAY2BGR), dst=q, scale=1 / 255)

    @staticmethod
    def thread(out, eye, way, color, wide):
        """A way as a line of the same width everywhere"""
        p = eye.see(way)[0]
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        k = np.unique(np.searchsorted(s, np.arange(0, s[-1] + 3, 3)).clip(0, len(p) - 1))
        p = p[k]
        jump = np.hypot(*np.diff(way[k], axis=0).T) > 8
        for i, j in pieces(~np.concatenate([jump, [False]])):
            cv2.polylines(out, [shift4(p[i:j + 1])], False, color, wide, cv2.LINE_AA, 4)
