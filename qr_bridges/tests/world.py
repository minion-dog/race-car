"""A small made-up world for the tests: a room with a floor and walls, cards that stand on the floor, and the camera of the car that looks at them.

    eye = Eye()                                         the lens of the real car (lane.LENS)
    room = Room(seed=3)                                 floor, walls and furniture by chance
    img = eye.look((x, y, heading), room, [stand(bridge, x, y, facing)])        a sharp picture, 640 x 360
    img = film(img, rng, turning=0.8, shutter=0.009)    the same as the real camera shows it: soft, smeared by the turning, with noise and the blocks of the video

Places are cm, directions rad, + = left. (x, y) of the car is the middle of its rear axle. The numbers for softness, shutter and noise were measured in films of the real car
(sim/real_look.py). This is a drawing and not the car: what is found out here has to be tried on the floor."""
import math
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1] / "sim")]
import card  # noqa: E402
import car_model  # noqa: E402
import finder  # noqa: E402
import pilot  # noqa: E402

# =====================================================================
# CONSTANTS
# =====================================================================

LENS = 290.0, 0.50, 322.0, 180.0, 0.05, -0.005, 3.38, 0.0      # as in lane.py: zoom, bend, middle column and row, tilt up, roll (rad), height (cm), looks so far to the left (rad)
AHEAD = 3.0                          # the lens is so far ahead of the rear axle (cm)
FINE = 3                             # a card is drawn with so many times more pixels, then made smaller
SOFT, SHUTTER, NOISE, QUALITY = (0.85, 1.35), (0.004, 0.012), 1.6, 45      # softness (pixels), how long the shutter is open (s), noise (of 255), quality of the video (jpg)
SCALE = 24                           # pixels a cm of the drawing of a card

# =====================================================================
# THINGS THAT STAND ON THE FLOOR
# =====================================================================


class Plate:
    """Something flat that stands on the floor and leans back a little."""

    def __init__(self, x: float, y: float, facing: float, wide: float, high: float, drawing: np.ndarray, lean: float = 0.0, up: float = 0.0):
        """x, y: the middle of its lower edge. facing: where it looks (rad). drawing: grey picture. lean: rad. up: so far above the floor (cm)."""
        self.x, self.y, self.facing, self.wide, self.high, self.lean, self.up = x, y, facing, wide, high, lean, up
        self.levels = [drawing.astype(np.uint8)]                    # the drawing in full, half, a quarter ... of its size
        while min(self.levels[-1].shape) > 24:
            q = self.levels[-1]
            self.levels.append(cv2.resize(q, (q.shape[1] // 2, q.shape[0] // 2), interpolation=cv2.INTER_AREA))


def stand(bridge, x: float, y: float, facing: float, lean: float = math.radians(card.FOLD), back: bool = True) -> list[Plate]:
    """A folded card: its front, and its white back that somebody sees who comes from the other side."""
    out = [Plate(x, y, facing, card.WIDE, card.HIGH, card.front(bridge, SCALE), lean)]
    if back:
        deep = 2 * card.HIGH * math.sin(lean)
        out.append(Plate(x - deep * math.cos(facing), y - deep * math.sin(facing), facing + math.pi, card.WIDE, card.HIGH, np.full((60, 80), 235, np.uint8), lean))
    return out


class Room:
    """Four walls with furniture and a floor, all by chance. The same seed gives the same room."""

    def __init__(self, seed: int = 0, size: tuple[float, float] = (460.0, 460.0), middle: tuple[float, float] = (0.0, 0.0)):
        """size: from wall to wall (cm)"""
        rng = np.random.default_rng([seed, 77])
        self.size, self.middle = size, middle
        self.floor = self.paint_floor(rng)
        self.wall = self.paint_wall(rng)
        self.far_floor = cv2.resize(cv2.GaussianBlur(self.floor, (0, 0), 5), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)

    @staticmethod
    def paint_floor(rng: np.random.Generator) -> np.ndarray:
        """A piece of floor of 128 x 128 cm that is laid again and again, 8 pixels a cm"""
        n, kind = 1024, rng.choice(("plain", "tiles", "wood", "carpet"))
        grain = cv2.GaussianBlur(rng.normal(0, 1, (n, n)).astype(np.float32), (0, 0), 2.0, borderType=cv2.BORDER_REFLECT)
        out = float(rng.uniform(80, 170)) + 12 * grain
        if kind == "tiles":
            step = int(rng.choice((256, 512)))
            for k in range(0, n, step):
                out[k:k + 3], out[:, k:k + 3] = out[k:k + 3] - 40, out[:, k:k + 3] - 40
        elif kind == "wood":
            for k in range(0, n, 128):
                out[k:k + 128] += rng.uniform(-14, 14)
                out[k:k + 2] -= 35
        elif kind == "carpet":
            out = out * 0.6 + rng.normal(0, 14, (n, n)).astype(np.float32)
        return np.clip(out, 5, 250).astype(np.uint8)

    def paint_wall(self, rng: np.random.Generator) -> np.ndarray:
        """All four walls one after the other, 2 pixels a cm, 250 cm high; row 0 is the floor"""
        long = int(2 * 2 * (self.size[0] + self.size[1]))
        out = np.full((500, long), float(rng.uniform(150, 200)), np.float32)
        out[:16] = rng.uniform(60, 110)                             # the skirting board
        for _ in range(long // 90):                                 # doors, cupboards, windows, posters, bins, legs of chairs
            w, h = rng.uniform(8, 160), rng.uniform(20, 380)
            x, low = rng.uniform(0, long - w), 0 if rng.random() < 0.7 else rng.uniform(60, 300)
            a, b, c, d = int(low), int(min(low + h, 500)), int(x), int(x + w)
            out[a:b, c:d] = rng.uniform(25, 215)
            if rng.random() < 0.6:                                  # with an edge of its own
                cv2.rectangle(out, (c, a), (d - 1, b - 1), float(rng.uniform(20, 120)), int(rng.integers(1, 7)))
        out[440:, :] = np.maximum(out[440:, :], 215)
        out += 4 * cv2.GaussianBlur(rng.normal(0, 1, out.shape).astype(np.float32), (0, 0), 3)
        return np.clip(out, 5, 250).astype(np.uint8)


# =====================================================================
# THE CAMERA
# =====================================================================


class Eye:
    """The camera of the car. It knows for every pixel where it looks."""

    def __init__(self, lens: tuple = LENS, coarse: int = 1):
        """lens: as LENS. coarse: 2 = floor and walls are drawn with half as many pixels a side, that is much quicker"""
        self.lens = lens
        self.ways = self.rays(*np.meshgrid(np.arange((coarse - 1) / 2, 640, coarse), np.arange((coarse - 1) / 2, 360, coarse)))

    def rays(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Column, row -> direction (ahead, left, up), length 1"""
        f, w, cx, cy, tilt, roll, _, yaw = self.lens
        du, dv, c, s = u - cx, v - cy, math.cos(roll), math.sin(roll)
        du, dv = c * du + s * dv, -s * du + c * dv
        r = np.maximum(np.hypot(du, dv), 1e-6)
        a = np.arctan(w * r / f) / w
        right, down, z = np.sin(a) * du / r, np.sin(a) * dv / r, np.cos(a)
        ahead, left, up = z * math.cos(tilt) + down * math.sin(tilt), -right, z * math.sin(tilt) - down * math.cos(tilt)
        c, s = math.cos(yaw), math.sin(yaw)
        return np.stack([c * ahead - s * left, s * ahead + c * left, up], -1).astype(np.float32)

    def pixel(self, ahead, left, up) -> tuple[np.ndarray, np.ndarray]:
        """The other way round: cm ahead of the lens, to its left, above the floor -> column, row (nan: behind the camera)"""
        f, w, cx, cy, tilt, roll, high, yaw = self.lens
        x, y, d = np.broadcast_arrays(np.asarray(ahead, float), np.asarray(left, float), high - np.asarray(up, float))
        x, y = math.cos(yaw) * x + math.sin(yaw) * y, math.cos(yaw) * y - math.sin(yaw) * x
        z, down, right = x * math.cos(tilt) - d * math.sin(tilt), x * math.sin(tilt) + d * math.cos(tilt), -y
        flat = np.maximum(np.hypot(right, down), 1e-9)
        a = np.arctan2(flat, z)
        r = np.where(a < 1.4, np.tan(np.minimum(a * w, 1.5)) * f / w, np.nan)
        du, dv, c, s = r * right / flat, r * down / flat, math.cos(roll), math.sin(roll)
        return cx + c * du - s * dv, cy + s * du + c * dv

    def look(self, car: tuple[float, float, float], room: Room | None, plates: list, bright: float = 1.0) -> np.ndarray:
        """A sharp picture in colour. plates: Plates or lists of them. What stands nearer hides what is behind it."""
        flat = [p for q in plates for p in (q if isinstance(q, (list, tuple)) else [q])]
        c, s = math.cos(car[2]), math.sin(car[2])
        lens = car[0] + AHEAD * c, car[1] + AHEAD * s
        out = np.full((360, 640), 120, np.uint8) if room is None else self.background(lens, c, s, room)
        for p in sorted(flat, key=lambda p: -math.hypot(p.x - lens[0], p.y - lens[1])):
            self.draw(out, p, lens, c, s)
        if bright != 1.0:
            out = cv2.convertScaleAbs(out, alpha=bright)
        return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)

    def background(self, lens: tuple[float, float], c: float, s: float, room: Room) -> np.ndarray:
        """Floor and walls"""
        a, b, up = self.ways[..., 0], self.ways[..., 1], self.ways[..., 2]
        x, y = c * a - s * b, s * a + c * b
        x0, y0 = lens[0] - room.middle[0], lens[1] - room.middle[1]
        wide, deep = room.size[0] / 2, room.size[1] / 2
        with np.errstate(divide="ignore", invalid="ignore"):
            to_x = np.where(x > 0, (wide - x0) / x, (-wide - x0) / x)
            to_y = np.where(y > 0, (deep - y0) / y, (-deep - y0) / y)
        wall = np.minimum(np.abs(to_x), np.abs(to_y))
        down = np.where(up < -1e-4, self.lens[6] / np.maximum(-up, 1e-4), 1e9).astype(np.float32)
        near = np.minimum(down, 2000.0)
        u, v = ((lens[0] + near * x) * 8) % 1023, ((lens[1] + near * y) * 8) % 1023
        ground = cv2.remap(room.floor, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)
        far = cv2.remap(room.far_floor, (u / 4).astype(np.float32), (v / 4).astype(np.float32), cv2.INTER_LINEAR)
        ground = np.where(down > 45, far, ground)
        px, py = x0 + wall * x, y0 + wall * y
        side = np.where(np.abs(to_x) < np.abs(to_y), np.where(x > 0, py + deep, 2 * deep + 2 * wide + deep - py), np.where(y > 0, 2 * deep + wide - px, 4 * deep + 2 * wide + px + wide))
        long = room.wall.shape[1]
        paint = cv2.remap(room.wall, (side * 2 % (long - 1)).astype(np.float32), np.clip((self.lens[6] + wall * up) * 2, 0, 499).astype(np.float32), cv2.INTER_LINEAR)
        out = np.where(down < wall, ground, paint).astype(np.uint8)
        return out if len(out) == 360 else cv2.resize(out, (640, 360), interpolation=cv2.INTER_LINEAR)

    def draw(self, out: np.ndarray, p: Plate, lens: tuple[float, float], c: float, s: float) -> None:
        """Sets one plate into the picture"""
        dx, dy, turn = p.x - lens[0], p.y - lens[1], p.facing
        low = np.array([c * dx + s * dy, -s * dx + c * dy, p.up - self.lens[6]])                    # the middle of its lower edge, as the lens sees it
        fx, fy = c * math.cos(turn) + s * math.sin(turn), -s * math.cos(turn) + c * math.sin(turn)
        side, rise = np.array([-fy, fx, 0.0]), np.array([-math.sin(p.lean) * fx, -math.sin(p.lean) * fy, math.cos(p.lean)])      # to the right and up in the drawing
        show = np.array([math.cos(p.lean) * fx, math.cos(p.lean) * fy, math.sin(p.lean)])
        if low @ show > -0.3:                                                                       # one sees it from behind
            return
        k = np.linspace(0, 1, 13)
        edge = [low + np.outer(q - 0.5, side * p.wide) + np.outer(r, rise * p.high) for q, r in ((k, 0 * k), (k, 0 * k + 1), (0 * k, k), (0 * k + 1, k))]
        edge = np.concatenate(edge)
        edge = edge[edge[:, 0] > 0.5]
        if len(edge) < 4:
            return
        u, v = self.pixel(edge[:, 0], edge[:, 1], edge[:, 2] + self.lens[6])
        u, v = u[np.isfinite(u)], v[np.isfinite(v)]
        if len(u) < 4 or u.max() < 0 or u.min() > 639 or v.max() < 0 or v.min() > 359:
            return
        a, b, e, g = max(int(u.min()) - 2, 0), min(int(u.max()) + 3, 640), max(int(v.min()) - 2, 0), min(int(v.max()) + 3, 360)
        if b - a < 2 or g - e < 2:
            return
        fine = FINE if (b - a) * (g - e) < 60000 else 2
        ways = self.rays(*np.meshgrid(a + (np.arange((b - a) * fine) + 0.5) / fine - 0.5, e + (np.arange((g - e) * fine) + 0.5) / fine - 0.5))
        hit = ways @ show.astype(np.float32)
        deep = float(low @ show) / np.where(hit < -1e-4, hit, np.nan)
        x = (deep * (ways @ side.astype(np.float32)) - float(low @ side)) / p.wide + 0.5
        y = (deep * (ways @ rise.astype(np.float32)) - float(low @ rise)) / p.high
        inside = (x >= 0) & (x < 1) & (y >= 0) & (y < 1)                                            # nan is never inside
        shrink = p.levels[0].shape[1] / max((u.max() - u.min()) * fine, 1.0)
        small = p.levels[min(max(int(math.log2(max(shrink, 1.0)) + 0.3), 0), len(p.levels) - 1)]
        h, w = small.shape
        paint = cv2.remap(small, (np.nan_to_num(x) * w - 0.5).astype(np.float32), ((1 - np.nan_to_num(y)) * h - 0.5).astype(np.float32), cv2.INTER_LINEAR, None, cv2.BORDER_REPLICATE)
        there = cv2.resize(inside.astype(np.float32), (b - a, g - e), interpolation=cv2.INTER_AREA)
        paint = cv2.resize(np.where(inside, paint, 0).astype(np.float32), (b - a, g - e), interpolation=cv2.INTER_AREA)
        part = out[e:g, a:b]
        part[:] = np.clip(part * (1 - there) + paint + 0.5, 0, 255).astype(np.uint8)


def smear(img: np.ndarray, across: float, down: float = 0.0) -> np.ndarray:
    """Smears a picture over so many pixels to the side and down, as a shutter does that is open while the car turns or nods"""
    for long, turn in ((abs(across), False), (abs(down), True)):
        if long < 0.3:
            continue
        n = 2 * int(math.ceil((long - 1) / 2)) + 1 if long > 1 else 3
        kernel = np.zeros(n, np.float32)
        kernel[n // 2] = 1.0
        for k in range(1, n // 2 + 1):
            kernel[n // 2 - k] = kernel[n // 2 + k] = min(max((long - (2 * k - 1)) / 2, 0.0), 1.0) if long > 1 else long / 8
        kernel /= kernel.sum()
        img = cv2.sepFilter2D(img, -1, np.ones(1, np.float32) if turn else kernel, kernel if turn else np.ones(1, np.float32), borderType=cv2.BORDER_REPLICATE)
    return img


def film(img: np.ndarray, rng: np.random.Generator, turning: float = 0.0, shutter: float | None = None, soft: float | None = None, noise: float = NOISE, quality: int = QUALITY, nod: float = 0.0) -> np.ndarray:
    """What the real camera makes of a sharp picture. turning: how fast the car turns (rad/s); nod: how fast it nods (rad/s)."""
    shutter = rng.uniform(*SHUTTER) if shutter is None else shutter
    soft = rng.uniform(*SOFT) if soft is None else soft
    img = smear(img, turning * shutter * LENS[0], nod * shutter * LENS[0])
    img = cv2.GaussianBlur(img, (0, 0), soft)
    if noise:
        grain = noise * rng.standard_normal(img.shape[:2], np.float32)
        img = np.clip(img + grain[..., None], 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], 1) if quality else img


# =====================================================================
# A DRIVE
# =====================================================================

PICTURE_S, SEND_S = 1 / 29, 0.04     # a picture comes, and a command is sent, every so many seconds
HOLES = (0.004, 0.11), (0.0006, 0.36)                # chance that no picture comes for so long (s); the real WiFi does that
CAR = [(-1.5, -1.65), (-1.5, 0), (-1.5, 1.65), (1, 1.65), (3.5, 1.65), (6, 1.65), (6, 0.8), (6, 0), (6, -0.8), (6, -1.65), (3.5, -1.65), (1, -1.65)]       # its outline: cm ahead of the rear axle, cm to the left


def some_car(rng: np.random.Generator, x: float, y: float, th: float, **own) -> dict:
    """A car like the real ones: weaker or stronger, crooked wheels or not, its speed jumps (car_model.ROUGH)"""
    r, pick = car_model.ROUGH, lambda q: float(rng.uniform(*q))
    how = dict(power=pick((0.8, 1.05)), bend=pick((0.9, 1.1)), dead=pick((0.12, 0.145)), wheels=pick((0.01, 0.03)), grip=pick((300, 500)), dead_gas=pick((0.13, 0.17)), down=pick((0.19, 0.27)) * r["slows"],
               rub=pick(r["rub"]), pull=pick((0, 1)), free=r["free"], kick=r["kick"], holds=(pick(r["holds"][0]), pick(r["holds"][1])), wander=0.05, play=0.0025, rng=rng)
    return car_model.new(x, y, th, **{**how, **own})


class Drive:
    """The pilot drives a simulated car among cards.

    pictures=True: it gets drawn pictures, and finder.py looks for the cards in them. False: what the finder would say is worked out from the places, with errors as big as those in the pictures;
    that is a hundred times as quick, for many drives."""

    def __init__(self, cards: list, start: tuple = (0.0, 0.0, 0.0), seed: int = 1, pictures: bool = False, room: Room | None = None, holes: tuple = HOLES, yaw: float = 0.0, **own):
        """cards: [(card.Bridge, x, y, facing)]. yaw: the camera looks so far to the left (rad). own: how this car is, see car_model.new"""
        self.rng, self.cards, self.pictures, self.holes = np.random.default_rng([seed, 5]), cards, pictures, holes
        self.car, self.eye, self.pilot, self.yaw = some_car(self.rng, *start, **own), Eye((*LENS[:7], yaw)), pilot.Pilot(), yaw
        self.plates = [stand(*q) for q in cards] if pictures else []
        self.room, self.eyes, self.bright = room or (Room(seed) if pictures else None), pilot.Eyes(), float(self.rng.uniform(0.65, 1.0))
        self.t, self.next_picture, self.next_send, self.command, self.last = 0.0, 0.0, 0.0, (0x80, 0x80), None
        self.air, self.cm, self.trail, self.words, self.blind, self.img = 99.0, 0.0, [], [], False, None      # air: the least room there was between car and card (cm), less than 0 = touched
        self.oldest, self.frozen = 0.0, False                                                 # with throttle on the newest picture was never older than this (s); frozen: the camera sends the same picture again and again

    def run(self, seconds: float, until=None) -> "Drive":
        """Drives on until the time is up, the pilot stops or until(self) is true"""
        end = self.t + seconds
        while self.t < end:
            if self.t >= self.next_picture and not self.blind:
                hole = [long for chance, long in self.holes if self.rng.random() < chance]
                self.next_picture = self.t + (max(hole) if hole else PICTURE_S)
                self.last = self.last if self.frozen else self.t
                self.pilot.see(self.t, *(self.eyes.look(self.img if self.frozen else self.picture(), self.pilot.near()) if self.pictures else (*self.guess()[:2], 0.0) if self.frozen else self.guess()))
                self.next_send = min(self.next_send, self.t)
            if self.t >= self.next_send:
                self.command, self.next_send = self.pilot.drive(self.t), self.t + SEND_S
                if abs(self.command[1] - 0x80) > 8:
                    self.oldest = max(self.oldest, self.t - (self.last if self.last is not None else -9.0))
                if not self.words or self.words[-1][1:] != (self.pilot.word, self.pilot.text):
                    self.words.append((round(self.t, 2), self.pilot.word, self.pilot.text))
            x, y = self.car["x"], self.car["y"]
            self.car = car_model.step(self.car, *self.command, 0.01)
            self.t += 0.01
            self.cm += math.hypot(self.car["x"] - x, self.car["y"] - y)
            self.trail.append((self.t, self.car["x"], self.car["y"], self.car["th"], self.car["v"]))
            if len(self.trail) % 2 == 0:
                self.air = min(self.air, self.room_left())
            if until and until(self) or self.pilot.word in ("STOPPED", "FINISHED", "NO CARD FOUND") and not self.pilot.going and self.car["v"] < 0.5:
                break
        return self

    def go(self) -> "Drive":
        """Presses G after one second of standing"""
        self.run(1.0, lambda d: False) if not self.pilot.going else None
        self.pilot.go(self.t)
        return self

    def room_left(self) -> float:
        """cm between the outline of the car and the nearest card"""
        out, (c, s) = 99.0, (math.cos(self.car["th"]), math.sin(self.car["th"]))
        q = np.array(CAR) @ np.array([[c, s], [-s, c]]) + (self.car["x"], self.car["y"])
        deep = 2 * card.HIGH * math.sin(math.radians(card.FOLD))
        for _, x, y, facing in self.cards:
            c, s = math.cos(facing), math.sin(facing)
            a, b = (q - (x, y)) @ (c, s), np.abs((q - (x, y)) @ (-s, c)) - card.WIDE / 2
            far = np.hypot(np.maximum(np.maximum(a, -deep - a), 0), np.maximum(b, 0))
            out = min(out, float(np.where(far > 0, far, np.maximum(np.maximum(a, -deep - a), b)).min()))
        return out

    def picture(self) -> np.ndarray:
        """What the camera shows now"""
        c = self.car
        self.img = film(self.eye.look((c["x"], c["y"], c["th"]), self.room, self.plates, self.bright), self.rng, turning=c["k"] * c["v"])
        return self.img

    def guess(self) -> tuple[list, list[float], float]:
        """What Eyes.look would say to such a picture"""
        c, out = self.car, []
        x, y, th = c["x"] + AHEAD * math.cos(c["th"]), c["y"] + AHEAD * math.sin(c["th"]), c["th"]
        n = self.rng.normal
        for i, (bridge, a, b, facing) in enumerate(self.cards):
            far, side = math.hypot(a - x, b - y), pilot.lane.wrap(math.atan2(b - y, a - x) - th)
            face = pilot.lane.wrap(facing - th - side - math.pi)
            if abs(face) > 1.05 or abs(side) > 1.1 or self.rng.random() > np.interp(far, (0, 120, 150, 180, 210), (0.98, 0.98, 0.85, 0.6, 0.0)) or self.hidden(i, x, y, a, b):
                continue
            u, v = np.array([-1, 1, 1, -1]) * card.FRAME / 2, card.MIDDLE + np.array([1, 1, -1, -1]) * card.FRAME / 2
            lean = math.radians(card.FOLD)
            px, py = a - x - math.cos(facing) * v * math.sin(lean) - math.sin(facing) * u, b - y - math.sin(facing) * v * math.sin(lean) + math.cos(facing) * u
            u, v = self.eye.pixel(math.cos(th) * px + math.sin(th) * py, -math.sin(th) * px + math.cos(th) * py, v * math.cos(lean))
            if not (np.isfinite(u).all() and u.min() > 2 and u.max() < 637 and v.min() > 2 and v.max() < 357):
                continue
            hard = far / math.cos(face) + 6 * abs(c["k"] * c["v"])
            read = self.rng.random() < 0.97 * min(max((58 - hard) / 15, 0), 1)
            out.append((finder.Seen(far + 0.7 + n(0, 0.15 + 0.003 * far), side - self.yaw + n(0, 0.012), face + n(0, 0.015 + 0.0003 * far), None, 0.9), bridge if read else None))
        was, self.was = getattr(self, "was", (c["x"], c["y"], c["th"])), (c["x"], c["y"], c["th"])
        turn = pilot.lane.wrap(c["th"] - was[2])
        moved = math.hypot(c["x"] - was[0], c["y"] - was[1]) > 0.1 or abs(turn) > 0.003
        return out, [] if self.rng.random() < 0.02 else [turn * (1 + n(0, 0.02)) + n(0, 0.003) * moved], 5.0 if moved else 0.08

    def hidden(self, i: int, x: float, y: float, a: float, b: float) -> bool:
        """Does another card stand in between?"""
        for j, (_, p, q, facing) in enumerate(self.cards):
            if j != i:
                dx, dy, ex, ey = a - x, b - y, -math.sin(facing) * card.WIDE, math.cos(facing) * card.WIDE
                cross = dx * ey - dy * ex
                if abs(cross) > 1e-6:
                    px, py = p - ex / 2 - x, q - ey / 2 - y
                    if 0.02 < (px * ey - py * ex) / cross < 0.98 and 0 < (px * dy - py * dx) / cross < 1:
                        return True
        return False


# =====================================================================
# HOW THE CARDS STAND
# =====================================================================


def ring(side: float = 90.0, way: str = "LEFT", rng: np.random.Generator | None = None) -> tuple[list, tuple]:
    """Four cards in a square, each one shows to the next, the last one to the first: a road without an end. -> cards, where the car starts. rng: they do not stand exactly"""
    out, m = [], 1 if way == "LEFT" else -1
    for i in range(4):
        a, x, y = i * math.pi / 2, side / 2 + 20, -side / 2
        off = rng.uniform(-1, 1, 3) * (7, 7, 0.26) if rng else (0, 0, 0)
        x, y = math.cos(a) * x - math.sin(a) * y + off[0], math.sin(a) * x + math.cos(a) * y + off[1]
        out.append((card.Bridge(i + 1, (i + 1) % 4 + 1, way, False), x, m * y, m * (math.pi + a + off[2])))
    return out, (side / 2 - 45.0, -m * side / 2, 0.0)


def beyond(q: tuple, rng: np.random.Generator) -> tuple[float, float, float]:
    """Where the card should stand that comes after this one (one of Drive.cards): 80 to 120 cm further, where its arrow shows. -> x, y, facing"""
    (_, _, way, _), x, y, facing = q
    th, back = facing + math.pi, 0.0 if way == "AHEAD" else 30.0                              # th: the way of the car that comes to it; it turns off before the card
    x, y = x - back * math.cos(th), y - back * math.sin(th)
    th += {"LEFT": math.pi / 2, "RIGHT": -math.pi / 2}.get(way, 0.0)
    far, off = rng.uniform(80, 120), rng.uniform(-8, 8)
    return x + far * math.cos(th) - off * math.sin(th), y + far * math.sin(th) + off * math.cos(th), th + math.pi + rng.uniform(-0.2, 0.2)


def route(rng: np.random.Generator, n: int = 5, last: bool = True, ways: tuple = card.WAYS) -> tuple[list, tuple]:
    """A road by chance that does not cross itself: from card to card 75 to 125 cm. -> cards, where the car starts"""
    while True:
        x, y, th, out, line = 0.0, 0.0, 0.0, [], [(0.0, 0.0)]
        for i in range(n):
            far, off, way = rng.uniform(75, 125) if i else rng.uniform(50, 80), rng.uniform(-10, 10), str(rng.choice(ways))
            out.append((card.Bridge(i + 1, None if last and i == n - 1 else i + 2, way if not last or i < n - 1 else "", last and i == n - 1),
                        x + far * math.cos(th) - off * math.sin(th), y + far * math.sin(th) + off * math.cos(th), th + math.pi + rng.uniform(-0.3, 0.3)))
            go = far + 10 if way == "AHEAD" else far - 30                                      # it turns off before the card
            x, y = x + go * math.cos(th), y + go * math.sin(th)
            th += {"LEFT": math.pi / 2, "RIGHT": -math.pi / 2}.get(way, 0.0)
            line.append((x, y))
        spots, good = np.array([q[1:3] for q in out]), True
        for i in range(n):
            for j in range(n):
                if i != j:
                    a, b = np.array(line[i]), np.array(line[i + 1])
                    k = np.clip(((spots[j] - a) @ (b - a)) / max((b - a) @ (b - a), 1e-6), 0, 1)
                    near = np.hypot(*(a + k * (b - a) - spots[j]))
                    good &= near > (28 if j == i - 1 else 45) or (j == i - 1 and out[j][0].way == "AHEAD")
        if good:
            return out, (0.0, 0.0, 0.0)
