"""The board of the virtual cars in the 3D world of the simulator (simulator/): from above, from behind a car, or through its own camera, with the simulator's instruments.

    stage = Stage(plan)                                       None of it moves a car: it only draws what the game tells
    picture = stage.above(cars, trails, t)                    1280 x 720, every car in its own paint
    picture = stage.follow("behind", 1, cars, trails, t)      behind car 2; "camera": what its camera has sent, seen = (JPEG, where something stands in it)

Without the folder simulator/ there is no Stage (ready() is False) and the window draws its flat board instead."""
import math
import sys
import time
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOM = HERE.parent / "simulator"
if ROOM.exists() and str(ROOM) not in sys.path:
    sys.path.append(str(ROOM))                         # at the end: its boards.py and sim/ are other ones than ours
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import car_view  # noqa: E402
import game  # noqa: E402
import paint  # noqa: E402
import sim  # noqa: E402
import traffic  # noqa: E402

try:
    import car3d  # noqa: E402
    import direction  # noqa: E402
    import wheels  # noqa: E402
    import world3d  # noqa: E402
    from worlds import WORLDS  # noqa: E402
except ImportError:
    world3d, WORLDS = None, []

W, H = 1280, 720
PAINTS = None, (214, 36, 36), (28, 104, 214), (236, 236, 236)      # car 1 to 4 (red, green, blue): yellow as the real one, red, blue, white, as in car_view.LOOKS
PAPER = 235, 235, 235
SKY, MISTY = 392, 70                                   # as in the simulator: so many rows of the camera picture are above the floor; over so many the floor goes over into the room
PLACES = dict(oval="RACE TRACK", bean="CITY", rectangle="SPORTS HALL", triangle="SPACE", free="BEACH", L="JUNGLE", pink="PALM CITY", white1="VOLCANO", long="SNOW MOUNTAIN", **{"deep bean": "SUNSET"})
AT_NIGHT = "CITY AT NIGHT"
FACE = 58                                              # so large is a sign in the view from above (pixels)
LATE_S = 0.045                                         # the window shows the game so much later: then there is always a state before and one after


def ready():
    """Can the 3D world be shown at all?"""
    return world3d is not None and (ROOM / "world.npz").exists()


class Smooth:
    """The states of the game come when they come; the screen wants the cars at equal steps"""

    def __init__(self):
        self.q, self.ahead = deque(maxlen=12), None

    def add(self, state, now):
        if self.q and state["t"] == self.q[-1]["t"]:
            return
        if self.q and state["t"] < self.q[-1]["t"]:                                 # a new game
            self.q.clear()
        self.q.append(state)
        ahead = state["t"] - now
        self.ahead = ahead if self.ahead is None or abs(ahead - self.ahead) > 0.3 else self.ahead + 0.05 * (ahead - self.ahead)

    def cars(self, now):
        """Every car at this moment"""
        t, q = now + self.ahead - LATE_S, self.q
        k = next((i for i in range(len(q) - 1, 0, -1) if q[i - 1]["t"] <= t), None)
        if k is None:
            return q[0]["cars"] if t < q[0]["t"] else q[-1]["cars"]
        a, b = q[k - 1], q[k]
        f = min(max((t - a["t"]) / (b["t"] - a["t"]), 0.0), 1.0)
        out = []
        for c, d in zip(a["cars"], b["cars"]):
            if math.hypot(d["x"] - c["x"], d["y"] - c["y"]) < 12:                   # else it was put somewhere else
                d = dict(d, **{n: c[n] + f * (d[n] - c[n]) for n in ("x", "y", "v")}, th=c["th"] + f * math.remainder(d["th"] - c["th"], 2 * math.pi))
            out.append(d)
        return out


def axle(q):
    """The place of its back axle, from there the 3D car is drawn. The game tells the middle"""
    return q["x"] - sim.MIDDLE * math.cos(q["th"]), q["y"] - sim.MIDDLE * math.sin(q["th"])


def steered(q):
    return max(-1.0, min(1.0, (q.get("steer", 128) - 128) / 127))


class Stage:
    def __init__(self, plan, place=None, panels=()):
        """panels: where nothing of the road may lie in the view from above: (left, top, right, bottom)"""
        self.plan, self.hud, self.rolls, self.scene, self.last = plan, None, [0.0] * game.MOST, None, None
        self.board = plan.board()
        names = [q["name"] for q in WORLDS]
        self.place = names.index(place or (AT_NIGHT if plan.night else PLACES.get(plan.shape, names[0])))
        self.things = plan.things()
        if any(name == "person" for name, _ in plan.signs()) and self.things:      # all pictures of the walk now: later each would cost a moment while somebody drives
            traffic.ready(plan.number)
        grey = np.arange(256)[:, None] / 170.0
        self.tint = np.clip(grey * (0.35 * np.array(PAPER) + 0.65 * 200), 0, 255).astype(np.uint8)[None]
        self.much = np.repeat(np.linspace(1, 0, MISTY, dtype=np.float32)[:, None] ** 1.5, W, 1)
        if not plan.empty:
            self.board.world, keep = self.place, (car3d.PANELS, car3d.ROUND)
            car3d.PANELS, car3d.ROUND = tuple(panels), ()
            try:
                self.scene = world3d.Scene(self.board)
            finally:
                car3d.PANELS, car3d.ROUND = keep
        i = self.board.before_bend(game.STRAIGHT)
        self.start = float(self.board.mid[i][0]), float(self.board.mid[i][1]), float(self.board.way[i])

    @property
    def name(self):
        return WORLDS[self.place]["name"]

    def other_place(self):
        """The next world around the same board"""
        self.place = (self.place + 1) % len(WORLDS)
        if self.scene is not None:
            self.board.world, self.scene.world = self.place, WORLDS[self.place]

    def grid(self, n):
        """Where the cars stand before anybody moves"""
        out = []
        for i in range(n if self.plan.race else min(n, 1)):
            k = (self.board.before_bend(game.STRAIGHT) - round(game.GRID * i / self.board.step)) % self.board.n
            th = float(self.board.way[k])
            out.append(dict(x=float(self.board.mid[k][0]) + sim.MIDDLE * math.cos(th), y=float(self.board.mid[k][1]) + sim.MIDDLE * math.sin(th), th=th, v=0.0))
        return out

    # ---- the pictures
    def shot(self, view, me, cars, trails, t=0.0):
        """One picture of the 3D world with all cars and signs in it. t: second of the game, for the traffic light"""
        for i, q in enumerate(cars):
            if self.last and i < len(self.last):
                step = math.hypot(q["x"] - self.last[i][0], q["y"] - self.last[i][1])
                self.rolls[i] += (step if q["v"] >= 0 else -step) / 0.6 if step < 12 else 0.0
        self.last = [(q["x"], q["y"]) for q in cars]
        way = lambda i: np.array(trails[i], float) if trails and i < len(trails) and len(trails[i]) > 1 else None
        s, q = self.scene, cars[me]
        s.paint = PAINTS[me]
        s.others = [(*axle(c), c["th"], steered(c), self.rolls[i], PAINTS[i], way(i)) for i, c in enumerate(cars) if i != me]
        s.stands = []
        for thing in self.things:
            p = thing(t)
            facing, pose = traffic.walking(thing, t) if p.name == "person" else (p.facing, None)
            s.stands.append((traffic.solid(p.name, p.wide, self.plan.night, self.plan.number, pose), p.x, p.y, facing))
        x, y = axle(q)
        gas = q.get("gas", 128)
        return s.draw(dict(x=x, y=y, th=q["th"], v=q["v"], steer=steered(q), back=q["v"] < -0.5 or gas < 120), view, way(me), None, self.start)

    def eye(self):
        """The camera of the picture that was shown last (it is a few pictures old: the card works ahead)"""
        return self.scene.eyes[0][1] if self.scene.eyes else None

    def dot(self, x, y, z=0.0):
        """A place on the board -> place in the last picture, and how far ahead"""
        m, eye = self.scene.middle, self.eye()
        if eye is None:
            return (-1e4, -1e4), -1.0
        p, far = eye.see(np.array([[x - m[0], y - m[1], z]]))
        return (float(p[0, 0]), float(p[0, 1])), float(far[0])

    def pin_signs(self, img, t):
        """From above one would only see the upper edge of a sign: its face and its word are shown beside it"""
        for q in (thing(t) for thing in self.things):
            (u, v), far = self.dot(q.x, q.y)
            u, v = int(u), int(v)
            if far <= 0 or not (0 <= u < W and 0 <= v < H):
                continue
            face, there = traffic.head(q.name, FACE)
            word = traffic.short(q.name)
            wide = cv2.getTextSize((W, H), word, (0, 0), paint.SANS, 13, 650)[2] + 14
            w, h = max(FACE, wide), FACE + 22
            mid = self.board.mid[int(np.argmin(np.hypot(*(self.board.mid - (q.x, q.y)).T)))]
            (a, b), _ = self.dot(*mid)                                              # away from the road, so that it never lies over a car
            far = max(math.hypot(u - a, v - b), 1.0)
            x, y = int(u + (u - a) / far * (16 + w / 2) - w / 2), int(v + (v - b) / far * (16 + h / 2) - h / 2)
            x, y = min(max(x, 4), W - w - 4), min(max(y, 4), H - h - 4)
            cv2.line(img, (u, v), (x + w // 2, y + FACE // 2), (40, 40, 40), 3, cv2.LINE_AA)
            cv2.circle(img, (u, v), 5, (40, 40, 40), -1, cv2.LINE_AA)
            x0, m = x + (w - FACE) // 2, there[..., None].astype(np.float32) / 255
            dark = img[y + 4:y + 4 + FACE, x0 + 4:x0 + 4 + FACE]                      # its shadow on the picture
            dark[:] = (dark * (1 - 0.35 * m[:dark.shape[0], :dark.shape[1]])).astype(np.uint8)
            part = img[y:y + FACE, x0:x0 + FACE]
            part[:] = (part * (1 - m) + face * m).astype(np.uint8)
            paint.sheet(img, x + (w - wide) // 2, y + FACE + 3, wide, 18, paint.INK, 1)
            paint.text(img, word, x + w / 2, y + FACE + 17, 13, paint.WHITE, 650, "center")

    def above(self, cars, trails, t):
        img = self.shot("above", 0, cars, trails, t)
        self.pin_signs(img, t)
        return img

    def camera(self, q, seen):
        """What the camera of this car has really sent, in the colours of the room"""
        if seen is None:
            return np.full((H, W, 3), 30, np.uint8)
        img = cv2.resize(cv2.imdecode(np.frombuffer(seen[0], np.uint8), cv2.IMREAD_COLOR), (W, H), interpolation=cv2.INTER_LINEAR)
        if self.scene is None:
            return img
        img = cv2.LUT(img, self.tint)
        self.scene.begin(*self.start)
        self.scene.others, self.scene.stands = [], []   # the camera itself has seen them
        room, true = self.scene.sky(*axle(q), q["th"], SKY + MISTY), None
        if seen[1] is not None:                        # another car or a sign stands there: that stays as the camera has seen it
            true = img[:SKY + MISTY].copy()
        img[:SKY] = room[:SKY]
        far = img[SKY:SKY + MISTY]
        far[:] = cv2.blendLinear(np.ascontiguousarray(room[SKY:]), np.ascontiguousarray(far), self.much, 1 - self.much)
        if true is not None:
            a = cv2.resize(np.frombuffer(seen[1], np.uint8).reshape(car_view.UPPER, -1), (W, SKY + MISTY)).astype(np.float32) / 255
            img[:SKY + MISTY] = cv2.blendLinear(true, np.ascontiguousarray(img[:SKY + MISTY]), a, 1 - a)
        return img

    def follow(self, view, me, cars, trails, t, seen, values):
        """Car me from behind or through its camera, with the instruments of the simulator. values: what they show besides (hud.py)"""
        q = cars[me]
        if view == "camera" or self.scene is None:
            img = self.camera(q, seen)
            img = wheels.draw(img, q.get("k"), steered(q)) if self.scene is not None else img
        else:
            img = self.shot("behind", me, cars, trails, t)
        if self.hud is None:
            self.hud = direction.WayHud()
        b = self.board
        i = dict(v=abs(q["v"]), throttle=max(-1.0, min(1.0, (q.get("gas", 128) - 128) / 72)), steer=steered(q), car=(q["x"], q["y"], q["th"]), start=self.start, source="SIMULATION", flag=view == "camera" and self.scene is not None)
        if self.scene is not None:
            i.update(mid=b.mid, edges=[b.left, b.right], closed=True, trail=np.array(trails[me], float) if len(trails[me]) > 1 else None)
        return self.hud.draw(img, {**i, **values})
