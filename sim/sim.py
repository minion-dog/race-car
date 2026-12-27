"""The simulated world of the tests: a board, a car and the camera on it. SIMULATION: nothing here is a result of the real car.

    board = Board(4101, "oval")                 a board made from a seed (boards.py). The program never gets it, it only sees pictures
    board = Board(1, "pink")                    one of the three boards of the lab. The program never gets it either
    race = Race(board, driver, seed=1)          the car stands somewhere on the road, facing along it
    race.start()                                the driver looks while the car stands, then G. start(learn=True): then W, only the warm-up lap
    race.run(120, word="RACE")                  the warm-up lap: until the driver says RACE, but at most 120 seconds
    race.run(60)                                60 seconds of simulated time: a busy laptop changes nothing
    print(race.story())                         what happened

As hard as the real drives of 25 Dec 2026 were, as far as it could be measured in their films. The car (car_model.py): how it steers, speeds
up and brakes, how late it answers, when its tyres slip. The camera: how it was really mounted in ten drives, its shutter that smears a
picture, its nodding, and its clock with the pictures that come late or never. The boards (real_look.py): pens, dirt, paper that is not
flat. The walls of the room, from which the program reads how far it turned: a bit wrong, and now and then quite wrong.
Every race gets a slightly different car and camera, and the car is a bit stronger or weaker from second to second.
Not like the real car: no reflections, no people, no other cars, no bumps in the floor, no radio that fails."""

import ctypes
import math
from pathlib import Path

import cv2
import numpy as np

import boards
import car_model
import real_look
import view2

# =====================================================================
# CONSTANTS
# =====================================================================

LENS = (290.0, 0.50, 322.0, 180.0, 0.0210, -0.0170, 3.75)   # zoom, bend of the lens, middle column and row, tilt and roll (radians), height (cm)
AHEAD, MIDDLE = 3.0, 1.9            # from the rear axle to the camera and to the middle of the car (cm)
SCALE = 10.0                        # pixels per cm of the painted board
TOP = 196                           # first picture row with floor; above it the camera sees walls
FAR_ROWS = 44                       # so many rows from TOP on show the floor far away: a row is 0.4 cm of floor and more there
STEP = 0.005                        # one step of the simulation (s)
STAND_S = 2.0                       # so long the car stands in the picture before G: nobody is faster at the keyboard
ACT_S = 0.04                        # the program sends a command after every picture, and one more when the last is this old (s)
LOST_S = 0.5                        # race_car.py takes the throttle off when no picture was looked at for this long (s)
STILL_S = 3.0                       # standing still for this long ends a race (s)
SLACK = 3.0                         # so far may the middle of the car be over a solid line before the race ends: that is off the road, but it may come back by itself (cm)
AGAIN_ON = 0.5                      # it is back on the road when it is so far inside the line (cm)
HIT_S = 0.2                         # so long takes a hit from the side (s)
STICKS_V = 1.0                      # slower than this the car stands (cm/s): only a standing car can be held by something, see Race.stuck
STRAIGHT = 0.02                     # a road that bends less than this counts as straight (1/cm; it is a radius of 50 cm)

# This car, in every race a bit different. A pair is (usual value, give or take) in LEFT and RIGHT and (least, most) in the others
LEFT = RIGHT = (1.00, 0.04)         # how strongly it turns to the left and to the right, against the tables in car_model.py
PULL_VARIES = 0.12                  # share by which it pulls more or less to the side than usual
POWER = (0.84, 1.02)                # battery and floor
HABITS = dict(dead=(0.120, 0.145), wheels=(0.01, 0.03), grip=(300, 500), dead_gas=(0.13, 0.17), down=(0.19, 0.27), rub=(0.85, 1.2))     # see car_model.new
WANDER, PLAY = 0.05, 0.0025         # see car_model.new

# How the camera was mounted in ten real drives, against LENS and AHEAD: it looks so much higher (radians), it sits so much higher (share),
# further ahead (cm) and further left (cm), and looks so far to the left (radians)
CAMERAS = dict(
    long=((0.0130, -0.067, 0.35, 1.21, -0.026), (0.0114, -0.046, 0.42, 1.21, -0.027), (0.0006, 0.038, -0.21, 0.63, -0.021)),
    pink=((0.0159, -0.140, 0.90, -0.20, -0.002), (-0.0025, -0.024, 0.97, 0.58, -0.006), (0.0062, -0.086, 0.67, 0.48, -0.034), (0.0036, -0.099, 0.90, 0.0, -0.007)),
    white1=((0.0258, -0.112, 0.27, 0.0, -0.005), (0.0264, -0.107, 0.23, 0.11, -0.017), (0.0104, -0.121, 0.91, 0.13, 0.005)))

# The camera moves with the car
SMEAR = (0.06, 0.16, 0.36)          # a smeared picture is the mean of 1 to 4 sharp ones: one more for each of these ways that the car drives while the shutter is open (cm)
SMEAR_TURN = 3.0                    # and enough of them that no step of the turning is wider than this (pixels), but at most
SMEAR_MOST = 6                      # so many
NOD, NOD_S = 0.0035, 0.08           # it nods up and down by about this angle (radians), and after so long the next nod is a new one (s)
NOD_V = 15.0                        # from this speed on it nods as much as that; a standing car does not nod (cm/s)
NOD_STEP, NOD_MOST = 0.0015, 12     # the floor is worked out for every nod in steps of this angle (radians), up to so many steps
NOISE = 2.5                         # every pixel is a bit brighter or darker, by about this (of 255)
JPEG = [cv2.IMWRITE_JPEG_QUALITY, 30]                               # the pictures come as a small video: fine details are lost

# The clock of the camera, from 4868 pictures of three real drives: 30 pictures a second, but of every six the last one is never sent
PICTURE_S = 1 / 30
LATE_S = (0.006, 0.002, 0.007, 0.004, 0.042, None)                  # so late are six pictures in a row (s), give or take SHAKE_S
SHAKE_S = 0.002
MEAN_LATE_S = sum(LATE_S[:5]) / 5   # the dead times of the car were measured with these pictures: so much of them is not the car but the camera
LONG_GAPS = (0.11,) * 23 + (0.36, 0.49, 1.26)                       # 26 times in 22758 pictures nothing came for so long (s)
LONG_CHANCE = 26 / 22758 * 5 / 6
LOOK_S = (0.008, 0.009, 0.010, 0.011, 0.013, 0.015, 0.016, 0.020, 0.025, 0.037)     # so long the program looks at one picture (s): 10 values for 8413 pictures of real drives

# The walls: from them the program reads how far the car turned. Measured in the real films against the way that the car really drove
WALL = 3600                         # columns of the painted walls, all the way round the room
WALL_ZOOM = 284.0                   # the walls have their own zoom: in the turning test of the real car a full circle read 360 degrees
WALL_ZOOM_VARIES = 0.02             # share, from drive to drive
WALL_LEFT, WALL_RIGHT = (0.035, 0.020), (0.012, 0.015)              # they show so much more turning than there was (share), give or take, to the left and to the right
WALL_NEAR, WALL_WAVES = 0.0013, (4, 18)                             # things near the car move when it drives past them: radians for every cm, the same in every lap, in so many waves a lap
WALL_SLOW, WALL_SLOW_CM = 0.0013, 6.0                               # and as much again that is new in every lap and changes after so many cm
WALL_NOISE, WALL_SHARE = (0.0025, 0.0050), 0.022                    # every picture is a bit wrong: radians, and share of the turning
WALL_WRONG, WALL_WRONG_BY = (0.002, 0.018), 0.09                    # this share of the pictures is quite wrong, by about so much (radians)

# =====================================================================
# THE BOARD
# =====================================================================


class Board:
    """A board and the direction in which it is driven."""

    def __init__(self, seed: int, shape: str = "free", tight: bool = False, reverse: bool = False, run_on: float = 0.0, **more):
        """shape: long, pink or white1 = this board of the lab, and the seed means nothing. Everything else is a made-up board: see boards.make. reverse: against the clock.

        run_on: so many cm both solid lines run on in a straight line where the sharpest corner begins, as if the pen had not stopped there. See past_a_corner.
        """
        made = boards.real(shape) if shape in boards.REAL else boards.make(seed, shape, tight, **more)
        mid, left, right = made["mid"], made["left"], made["right"]
        if reverse:
            mid, left, right = mid[::-1], right[::-1], left[::-1]
        self.name = shape
        self.mid, self.left, self.right, self.dash, self.size = mid, left, right, made["dash"], made["size"]
        self.n = len(mid)
        self.step = boards.mean_step(mid)                           # from one point of the middle line to the next (cm)
        self.lap = self.n * self.step
        way = np.roll(mid, -4, 0) - np.roll(mid, 4, 0)
        self.way = np.arctan2(way[:, 1], way[:, 0])                 # direction of the road
        self.normal = np.stack([-np.sin(self.way), np.cos(self.way)], 1)                    # to the left of it
        self.half_left = np.array([np.hypot(*(left - q).T).min() for q in mid])             # from the middle to the solid lines (cm)
        self.half_right = np.array([np.hypot(*(right - q).T).min() for q in mid])
        self.strokes = self.past_a_corner(run_on) if run_on else []

    def past_a_corner(self, cm: float) -> list[np.ndarray]:
        """Returns two pen strokes, each as begin and end (cm): the left and the right line go straight on where the sharpest corner begins. One of them crosses the road behind the corner."""
        bent, i = np.abs(boards.bend(self.mid)), 0
        sharpest = int(bent.argmax())
        while i < self.n and bent[sharpest - i] > STRAIGHT:
            i += 1
        i = sharpest - i
        ahead = cm * np.array([math.cos(self.way[i]), math.sin(self.way[i])])
        lines = (self.mid[i] + side * (half[i] + real_look.INK_BESIDE) * self.normal[i] for side, half in ((1, self.half_left), (-1, self.half_right)))
        return [np.stack([q, q + ahead]) for q in lines]

    def before_bend(self, cm: float) -> int:
        """Returns a point of the middle line from which the road goes straight on for only about so many cm. Then a bend begins."""
        bent = np.abs(boards.bend(self.mid)) > STRAIGHT
        ahead = np.array([np.argmax(np.roll(bent, -i)) for i in range(self.n)]) * self.step
        return int(np.abs(ahead - cm).argmin())


# =====================================================================
# THE CAMERA
# =====================================================================


def rays(u: np.ndarray, v: np.ndarray, lens: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns where the camera looks at picture column u, row v: a direction as (ahead, to the left, down)."""
    zoom, bow, column, row, tilt, roll, _ = lens
    du, dv = u - column, v - row
    c, s = math.cos(roll), math.sin(roll)
    du, dv = c * du + s * dv, -s * du + c * dv
    r = np.maximum(np.hypot(du, dv), 1e-6)
    a = np.arctan(bow * r / zoom) / bow
    right, low, front = np.sin(a) * du / r, np.sin(a) * dv / r, np.cos(a)
    ahead = front * math.cos(tilt) + low * math.sin(tilt)
    down = low * math.cos(tilt) - front * math.sin(tilt)
    return ahead, -right, down


def floor_of(u: np.ndarray, v: np.ndarray, lens: tuple = LENS) -> tuple[np.ndarray, np.ndarray]:
    """Returns the point of the floor that is seen at picture column u, row v: cm ahead of the camera, cm to its left. 500 cm = above the floor."""
    ahead, left, down = rays(u, v, lens)
    reach = np.where(down > 0.03, lens[6] / np.maximum(down, 0.03), 500.0)
    return ahead * reach, left * reach


def picture_of(x: np.ndarray, y: np.ndarray, lens: tuple = LENS) -> tuple[np.ndarray, np.ndarray]:
    """The other way round: returns the column and row where a point of the floor is seen, x cm ahead of the camera and y cm to its left."""
    zoom, bow, column, row, tilt, roll, height = lens
    front = x * math.cos(tilt) - height * math.sin(tilt)
    low = x * math.sin(tilt) + height * math.cos(tilt)
    beside = np.maximum(np.hypot(y, low), 1e-9)
    r = np.tan(np.arctan2(beside, front) * bow) * zoom / bow
    du, dv = -r * y / beside, r * low / beside
    c, s = math.cos(roll), math.sin(roll)
    return column + c * du - s * dv, row + s * du + c * dv


class Camera:
    """What the camera of the car sees: the board on the floor and, above it, the walls of a room."""

    def __init__(self, board: Board, rng: np.random.Generator, lens: tuple = LENS, mount: tuple = (0.0, 0.0, 0.0), look: dict | None = None,
                 wall_zoom: float = WALL_ZOOM, flat: bool = False):
        """mount: the lens sits so much further ahead and left of its usual place (cm) and looks so far to the left (radians).

        look: None = like the pictures of the real car (real_look.py), or other colours, pens and lights (view2.PLAIN or view2.choose).
        flat: the paper has no hills. So a test knows exactly where in the picture something must be.
        """
        own = real_look.choose(board.name, rng)
        self.rng, self.lens, self.mount, self.wall_zoom, self.shutter = rng, lens, mount, wall_zoom, own["shutter"]
        self.grey = look is None                                    # grey pictures are drawn three times as quickly
        self.board = real_look.paint(board, own, rng, SCALE) if self.grey else view2.paint(board, look, SCALE)
        self.outside = (int(self.board[2, 2]),) * 3 if self.grey else tuple(self.board[:300].mean((0, 1)))      # behind the painted part the floor goes on in its own colour
        self.height = None if flat else real_look.hills(board, own, rng)
        self.floors: dict[int, tuple[list, list]] = {}
        soft = own["soft"]
        self.blur = (3 if soft <= 0.8 else 5 if soft <= 1.1 else 2 * math.ceil(2.5 * soft) + 1,) * 2, soft
        self.light = np.repeat(real_look.light(), 360 - TOP, 0).astype(np.float32)
        ahead = floor_of(np.full(360 - TOP, lens[2]), np.arange(TOP, 360, dtype=float), lens)[0]
        dark = real_look.paler(board.name, ahead)                   # how much of the darkness of the ink is left in every row
        self.pale = None if dark is None else [np.repeat(q[:, None], 640, 1).astype(np.float32) for q in (dark, (1 - dark) * own["paper"])]
        v, u = np.mgrid[0:TOP, 0:640].astype(float)
        ahead, left, _ = rays(u, v, (wall_zoom, *lens[1:]))
        self.turn = np.float32(np.arctan2(left, ahead) / (2 * math.pi) * WALL)
        self.row = np.float32(v)
        self.walls = self.paint_walls()
        noise = rng.normal(0, NOISE if self.grey else look["noise"], (8, 360, 640)).astype(np.int16)
        self.noise = noise if self.grey else np.repeat(noise[..., None], 3, 3)
        v, u = np.mgrid[TOP + 3:360:6, 8:640:16].astype(float)      # the hills change slowly: a coarse grid is enough for them
        self.coarse = [np.clip(q, -120, 120) for q in self.mounted(*floor_of(u, v, lens))]

    def paint_walls(self) -> np.ndarray:
        """Returns the walls of the room, unrolled: one column for every tenth of a degree, twice around."""
        coarse = np.float32(self.rng.uniform(40, 220, (4, 72)))     # furniture, doors, windows: something new every 5 degrees
        once = cv2.resize(np.concatenate([coarse, coarse[:, :1]], 1), (WALL, TOP), interpolation=cv2.INTER_LINEAR)
        return np.uint8(np.concatenate([once, once], 1))

    def picture(self, x: float, y: float, way: float, speed: float = 0.0, bend: float = 0.0, nod: float = 0.0, walls_off: float = 0.0) -> np.ndarray:
        """Returns the camera picture (360 x 640, colour) of a car whose rear axle is at x, y (cm) and which looks along way (radians).

        speed (cm/s) and bend (1/cm): how it moves while the shutter is open. nod: so much further up than usual the camera looks (radians).
        walls_off: the walls look as if the car had turned so much further to the left (radians).
        """
        cm = speed * self.shutter                                   # so far the car drives in this time; x, y and way are its place in the middle of it
        smooth = min(int(abs(cm * bend) * self.lens[0] / SMEAR_TURN) + 1, SMEAR_MOST)
        far, near = self.floor(min(max(round(nod / NOD_STEP), -NOD_MOST), NOD_MOST))
        nearer = self.hilly(x, y, way)
        ground = np.concatenate([self.mean(far, nearer[:FAR_ROWS], x, y, way, cm, bend),
                                 self.mean(near * max(1 + sum(abs(cm) > q for q in SMEAR), smooth), nearer[FAR_ROWS:], x, y, way, cm, bend)])
        ground = cv2.GaussianBlur(ground, *self.blur)
        if self.grey:
            if self.pale is not None:
                ground = cv2.add(cv2.multiply(ground, self.pale[0], dtype=cv2.CV_32F), self.pale[1], dtype=cv2.CV_8U)
            ground = cv2.multiply(ground, self.light, dtype=cv2.CV_8U)
        out = np.concatenate([self.room(way + walls_off, nod), ground])
        out = cv2.add(out, self.noise[int(self.rng.integers(8))], dtype=cv2.CV_8U)
        out = cv2.imdecode(cv2.imencode(".jpg", out, JPEG)[1], cv2.IMREAD_UNCHANGED)
        return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR) if self.grey else out

    def mean(self, floors: list, nearer: np.ndarray, x: float, y: float, way: float, cm: float, bend: float) -> np.ndarray:
        """Returns the mean of some pictures of the floor, one for every entry of floors, taken one after the other while the car drives cm."""
        for i, (ahead, left) in enumerate(floors):
            on = cm * ((i + 0.5) / len(floors) - 0.5)
            c, s = math.cos(way + bend * on), math.sin(way + bend * on)
            ahead, left = ahead * nearer, left * nearer
            px = cv2.addWeighted(ahead, c, left, -s, (x + (on + AHEAD) * c + view2.EDGE) * SCALE)
            py = cv2.addWeighted(ahead, s, left, c, (y + (on + AHEAD) * s + view2.EDGE) * SCALE)
            sharp = cv2.remap(self.board, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=self.outside)
            out = cv2.addWeighted(out, i / (i + 1), sharp, 1 / (i + 1), 0) if i else sharp
        return out

    def hilly(self, x: float, y: float, way: float) -> np.ndarray:
        """Returns for every pixel of the floor how much nearer it looks because the paper is not flat (1 = as on a flat floor)."""
        if self.height is None:
            return np.ones((360 - TOP, 640), np.float32)
        c, s = math.cos(way), math.sin(way)

        def height(ahead: np.ndarray, left: np.ndarray) -> np.ndarray:
            """Returns the height of the paper so many cm ahead and left of the rear axle."""
            px, py = x + c * ahead - s * left, y + s * ahead + c * left
            return cv2.remap(self.height, *(np.float32((q + view2.EDGE) / real_look.CELL) for q in (px, py)), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        back, front, left, right = height(np.array([[0.0, 5.0, 2.5, 2.5]]), np.array([[0.0, 0.0, 1.7, -1.7]]))[0]           # there the car stands on it: its wheels
        ahead, beside = self.coarse[0] + AHEAD, self.coarse[1]
        flat = (back + front) / 2 + (front - back) / 5.0 * (ahead - 2.5) + (left - right) / 3.4 * beside                    # the floor as the car stands on it
        higher = (height(ahead, beside) - flat) / LENS[6]
        return cv2.resize(1 - np.clip(higher, -0.35, 0.35).astype(np.float32), (640, 360 - TOP), interpolation=cv2.INTER_LINEAR)

    def room(self, way: float, nod: float) -> np.ndarray:
        """Returns the upper part of the picture: the walls, for a car that looks along way."""
        column = self.turn + np.float32((way / (2 * math.pi) % 1.0) * WALL + WALL / 2)      # the walls are painted twice round: this is never beyond their ends
        walls = cv2.remap(self.walls, column, self.row - np.float32(nod * self.wall_zoom), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return walls if self.grey else cv2.cvtColor(walls, cv2.COLOR_GRAY2BGR)

    def floor(self, nod: int) -> tuple[list, list]:
        """Returns the point of the floor that every point of the lower part of the picture shows: ahead of the camera and to the left, in pixels of the painted board.

        nod: in steps of NOD_STEP. First comes the part far away: there a row shows so much floor that four thinner rows are drawn for it. Then the near part.
        """
        if nod not in self.floors:
            lens = (*self.lens[:4], self.lens[4] + nod * NOD_STEP, *self.lens[5:])
            v, u = np.mgrid[TOP:360, 0:640].astype(float)

            def seen(rows: slice, lower: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
                """Returns the floor in these rows of the picture, or a part of a row lower."""
                return tuple(np.float32(q * SCALE) for q in self.mounted(*floor_of(u[rows], v[rows] + lower, lens)))

            self.floors[nod] = [seen(np.s_[:FAR_ROWS], (j - 1.5) / 4) for j in range(4)], [seen(np.s_[FAR_ROWS:])]
        return self.floors[nod]

    def mounted(self, ahead: np.ndarray, left: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The camera does not sit exactly where it should: from its own view to the one of a camera that does."""
        further, beside, turned = self.mount
        c, s = math.cos(turned), math.sin(turned)
        return ahead * c - left * s + further, ahead * s + left * c + beside


class WallErrors:
    """How far the walls seem to turn when the car turns: a bit wrong, because furniture near the car moves when it drives past, and now and then quite wrong."""

    def __init__(self, board: Board, rng: np.random.Generator):
        self.board, self.rng = board, rng
        self.left, self.right = rng.normal(*WALL_LEFT), rng.normal(*WALL_RIGHT)
        self.waves = np.arange(WALL_WAVES[0], WALL_WAVES[1] + 1)
        self.strength = rng.normal(0, 1, (2, len(self.waves))) / math.sqrt(len(self.waves))
        self.noise, self.wrong = rng.uniform(*WALL_NOISE), rng.uniform(*WALL_WRONG)
        self.slow, self.last, self.off = 0.0, None, 0.0

    def see(self, x: float, y: float, way: float) -> float:
        """The camera takes a picture here. Returns how far the walls in it are turned against the truth by now (radians)."""
        before = self.last or (x, y, way)
        self.last = x, y, way
        turn, cm = way - before[2], (x - before[0]) * math.cos(way) + (y - before[1]) * math.sin(way)
        if abs(cm) > 8:                                             # a hand moved the car
            cm = 0.0
        angle = 2 * math.pi * self.waves * int(np.hypot(*(self.board.mid - (x, y)).T).argmin()) / self.board.n
        near = float(self.strength[0] @ np.cos(angle) + self.strength[1] @ np.sin(angle))
        same = math.exp(-abs(cm) / WALL_SLOW_CM)
        self.slow = self.slow * same + math.sqrt(1 - same ** 2) * float(self.rng.normal())
        self.off += turn * (self.left if turn > 0 else self.right) + cm * (WALL_NEAR * near + WALL_SLOW * self.slow)
        self.off += (self.noise + WALL_SHARE * abs(turn)) * float(self.rng.normal()) * min(abs(cm) / 0.3, 1.0)      # before a standing car nothing moves
        if self.rng.random() < self.wrong and abs(cm) > 0.3:
            self.off += float(self.rng.normal(0, WALL_WRONG_BY))
        return self.off


# =====================================================================
# THE RACE
# =====================================================================


class Race:
    """One car on one board. The driver gets pictures and gives commands, exactly as race_car.py does it, but in simulated time."""

    def __init__(self, board: Board, driver, seed: int = 1, look: dict | None = None, knock: float = 0.0, pull: float = 1.0, rough: bool = False,
                 sight: float | None = None, aside: float = 0.0):
        """driver: see new_driver. look: other colours of the board, see Camera. knock: somebody pushed the camera, it looks so much higher (radians).

        pull: 1 = the car as it is now, it pulls to the right. 0 = its wheels are straight (car_model.new).
        rough: as rough as the car was in six real races (car_model.ROUGH): its speed jumps, and wheels at their stop hold it.
        sight: the camera looks up by exactly this angle, whatever drive lent it (radians). aside: it looks so much further to the left of where the car drives (radians).
        """
        rng = np.random.default_rng([seed, 1])
        self.driver, self.rng, self.seed = driver, rng, seed
        self.steer_left, self.steer_right = rng.normal(*LEFT), rng.normal(*RIGHT)
        self.power = rng.uniform(*POWER)
        self.throttle_error = int(rng.choice((-1, 0, 0, 1)))
        own = np.random.default_rng([seed, 3])
        self.habits = {name: own.uniform(*between) for name, between in HABITS.items()}
        self.habits.update(wander=WANDER, play=PLAY, rng=np.random.default_rng([seed, 4]), pull=pull * (1 + PULL_VARIES * own.normal()))
        if rough:                                                   # with random numbers of its own: everything else stays as it is without it
            more, own = car_model.ROUGH, np.random.default_rng([seed, 7])
            self.habits.update(down=self.habits["down"] * more["slows"], free=more["free"], kick=more["kick"], rub=own.uniform(*more["rub"]),
                               holds=tuple(own.uniform(*between) for between in more["holds"]))
        self.shake = np.random.default_rng([seed, 5])               # the random numbers of everything that moves the camera or its clock
        mounted = CAMERAS.get(board.name) or sum(CAMERAS.values(), ())                      # one of the real drives lends its camera
        higher, share, *mount = mounted[seed % len(mounted)]
        self.eye = dict(lens=(*LENS[:4], LENS[4] + higher + knock if sight is None else sight, LENS[5], LENS[6] * (1 + share)), mount=(*mount[:2], mount[2] + aside), look=look,
                        wall_zoom=WALL_ZOOM * (1 + WALL_ZOOM_VARIES * rng.normal()))
        self.view = "road"                                          # road: normal. floor: the road is gone from the picture. none: no pictures come
        self.t, self.clock = 0.0, 1000.0                            # seconds since the start; the driver's clock does not begin at 0
        self.n_picture, self.next_picture, self.next_act = int(self.shake.integers(len(LATE_S))), 0.0, 0.0
        self.sent = 0                                               # how many pictures arrived so far: the driver is told the number of every picture, some it never looks at
        self.t_looked, self.ready = 0.0, 0.0                        # when the last picture arrived that the driver has looked at; when it is done with the one it looks at now
        self.commands: list[tuple] = []                             # (time, steering byte, throttle byte, word)
        self.ages: list[float] = []                                 # and for every command: so old was the newest picture that the driver had looked at (s)
        self.path: list[tuple] = []                                 # (time, x, y, direction, speed) for every picture the driver looked at
        self.outs: list[tuple] = []                                 # (time, word, how far) whenever the middle of the car went over a solid line: half of the car is off the road then (s, cm)
        self.end: str | None = None                                 # why the race is over
        self.referee = True                                         # False: the race goes on, also beside the road and with a standing car
        self.stuck: int | None = None                               # a number: something holds the car. When it stands and its wheels are turned further than this (bytes from straight) it does not start
        self.lay(board)
        self.put(int(rng.integers(board.n)), rng.uniform(-2.5, 2.5), math.radians(rng.uniform(-6, 6)))

    # ---- what a test can do

    def lay(self, board: Board) -> None:
        """Lays this board on the floor of the same room, before the same car. After that the car must be put on it."""
        self.board, self.camera = board, Camera(board, np.random.default_rng([self.seed, 2]), **self.eye)
        self.walls = WallErrors(board, np.random.default_rng([self.seed, 6]))

    def put(self, place: int, side: float = 0.0, angle: float = 0.0) -> None:
        """Puts the car on the road by hand: at point `place` of the middle line, side cm left of it, turned by angle. Nobody tells the driver.

        Its dead times are shorter than the measured ones by MEAN_LATE_S: here the pictures come late by themselves.
        A hand takes a while: the pictures from before it have long arrived. And how far a hand turned the car says nothing about how wrong the walls look when it drives a bend.
        """
        self.coming, self.newest, self.looking, self.walls.last = [], None, None, None
        way = float(self.board.way[place % self.board.n]) + angle
        x, y = self.board.mid[place % self.board.n] + side * self.board.normal[place % self.board.n] - MIDDLE * np.array([math.cos(way), math.sin(way)])
        own = dict(self.habits, **{q: self.habits[q] - MEAN_LATE_S for q in ("dead", "dead_gas")})
        self.car = car_model.new(float(x), float(y), way, power=self.power, **own)
        self.place, self.side, self.beyond, self.still, self.nod = place % self.board.n, side, 0.0, 0.0, 0.0
        self.out, self.hit = False, None                            # is the middle of the car off the road now? What a hit from the side still does to the car
        self.driven, self.lap_from, self.t_lap, self.lap_times = 0.0, 0.0, self.t, []

    def throw(self, side: float, angle: float) -> None:
        """Something hits the car: within HIT_S it is moved side cm to its left and turned by angle (radians, + = to the left), while it drives on."""
        self.hit = [round(HIT_S / STEP), side, angle]

    def stand(self, seconds: float) -> None:
        """The car stands and the driver looks: is the road bright or dark? How does the camera sit?"""
        self.command, self.coming, self.newest, self.looking = (0x80, 0x80, "STOP"), [], None, None
        for _ in range(int(seconds * 29)):
            self.sent += 1
            self.driver.wait(self.shot(*self.pose(), self.walls.off), self.clock + self.t, self.sent)
            self.clock += 1 / 29

    def start(self, stand: float = STAND_S, learn: bool = False) -> None:
        """The car stands for so many seconds, then G. learn: W and not G, only the warm-up lap."""
        self.stand(stand)
        self.driver.start(learn=learn)

    def run(self, seconds: float = 60.0, laps: int | None = None, word: str | None = None) -> "Race":
        """Drives on for some seconds, or until so many whole laps are done, or until the driver says this word.

        It ends at once when the car is too far beside the road (SLACK) or stands still (STILL_S).
        """
        until = self.t + seconds
        while self.t < until and self.end is None and (laps is None or len(self.lap_times) < laps) and (word is None or self.command[2] != word):
            self.camera_step()
            self.driver_step()
            self.car_step()
            self.t += STEP
        return self

    @property
    def laps(self) -> float:
        """How many laps the car really drove since it was put down."""
        return self.driven / self.board.lap

    def story(self) -> str:
        """Tells in one line how the race went."""
        x, y = self.middle()
        what = self.end or "still driving"
        laps = ", ".join("%.1f" % q for q in self.lap_times) or "none"
        outs = ", ".join("%.1f s in %s by %.1f cm" % q for q in self.outs) or "never"
        return "%s after %.1f s and %.2f laps, at x %.0f y %.0f cm, %+.1f cm beside the middle, word %s; whole laps (s): %s; off the road: %s" % (
            what, self.t, self.laps, x, y, self.side, self.command[2], laps, outs)

    # ---- one step of 5 ms

    def camera_step(self) -> None:
        """The camera takes a picture when it is time, and those that arrive now are here. Only the newest one waits to be looked at."""
        if self.t >= self.next_picture:
            self.n_picture += 1
            self.next_picture += PICTURE_S if self.shake.random() > LONG_CHANCE else float(self.shake.choice(LONG_GAPS))
            same = math.exp(-PICTURE_S / NOD_S)                     # so much of the last nod is left
            self.nod = self.nod * same + math.sqrt(1 - same ** 2) * NOD * min(abs(self.car["v"]) / NOD_V, 1.0) * float(self.shake.normal())
            late, shake = LATE_S[self.n_picture % len(LATE_S)], float(self.shake.normal(0, SHAKE_S))
            if late is not None and self.view != "none":
                self.sent += 1
                self.coming.append((self.t + max(late + shake, 0.0), self.t, self.pose(), self.sent))
        while self.coming and self.t >= self.coming[0][0]:
            self.newest = self.coming.pop(0)

    def driver_step(self) -> None:
        """The driver looks at a picture (that takes a while) and gives a command right after it, and another one when no picture comes for a while.

        Nobody tells it when a picture was taken. It only knows when it arrived, and its number.
        """
        if self.looking is not None and self.t >= self.ready:
            arrived, taken, pose, number = self.looking
            self.driver.see(self.shot(*pose, self.walls.see(*pose[:3])), self.clock + arrived, number)
            self.path.append((taken, *pose[:4]))
            self.looking, self.t_looked, self.next_act = None, arrived, self.t
        if self.looking is None and self.newest is not None:
            self.looking, self.newest, self.ready = self.newest, None, self.t + float(self.shake.choice(LOOK_S))
        if self.t >= self.next_act:
            self.next_act = self.t + ACT_S
            steer, gas, word = self.driver.act(self.clock + self.t)
            if self.t - self.t_looked > LOST_S:
                gas = 0x80
            self.command = steer, gas, word
            self.commands.append((self.t, steer, gas, word))
            self.ages.append(self.t - self.t_looked)

    def car_step(self) -> None:
        """The car rolls on for 5 ms. Then: where on the road is it?"""
        steer, gas, _ = self.command
        before = self.car
        self.car["bend"] = self.steer_left if steer < 0x80 else self.steer_right
        self.car = car_model.step(self.car, steer, gas + self.throttle_error if gas > 0x80 else gas, STEP)
        if self.stuck is not None and before["v"] < STICKS_V and abs(car_model.arrived(self.car["line"], self.car["t"] - self.car["dead"], 1) - 0x80) > self.stuck:
            self.car.update(x=before["x"], y=before["y"], th=before["th"], v=0.0)
        if self.hit is not None:
            steps, side, angle = self.hit
            self.car["x"] -= side * STEP / HIT_S * math.sin(self.car["th"])
            self.car["y"] += side * STEP / HIT_S * math.cos(self.car["th"])
            self.car["th"] += angle * STEP / HIT_S
            self.hit = [steps - 1, side, angle] if steps > 1 else None
        x, y = self.middle()
        near = (self.place + np.arange(-14, 26)) % self.board.n
        j = int(np.argmin((self.board.mid[near, 0] - x) ** 2 + (self.board.mid[near, 1] - y) ** 2))
        self.driven += (j - 14) * self.board.step
        self.place = int(near[j])
        self.side = float((np.array([x, y]) - self.board.mid[self.place]) @ self.board.normal[self.place])
        if self.driven - self.lap_from >= self.board.lap:
            self.lap_times.append(self.t - self.t_lap)
            self.t_lap, self.lap_from = self.t, self.lap_from + self.board.lap
        half = self.board.half_left if self.side > 0 else self.board.half_right
        self.beyond = abs(self.side) - float(half[self.place])      # so far is the middle of the car over a solid line (cm); less than 0 = it is on the road
        if self.beyond > 0 and not self.out:
            self.outs.append((self.t, self.command[2], 0.0))
        self.out = self.beyond > (-AGAIN_ON if self.out else 0.0)
        if self.out:
            self.outs[-1] = (*self.outs[-1][:2], max(self.outs[-1][2], self.beyond))
        self.still = self.still + STEP if abs(self.car["v"]) < 0.5 else 0.0
        if not self.referee:
            return
        if self.beyond > SLACK:
            self.end = "left the road"
        elif self.still > STILL_S:
            self.end = "stands still"

    # ---- helpers

    def pose(self) -> tuple[float, ...]:
        """Returns what a picture of this moment depends on: place, direction, speed and bend of the car, and its nod."""
        return *(self.car[q] for q in ("x", "y", "th", "v", "k")), self.nod

    def shot(self, x: float, y: float, *more: float) -> np.ndarray:
        """Returns the picture that the driver gets from there. more: see Camera.picture."""
        far = 1e5 if self.view == "floor" else 0.0                  # so far away from the board there is nothing but floor
        return self.camera.picture(x + far, y, *more)

    def tightest(self, steer: int, speed: float) -> float:
        """Returns the bend (1/cm, + = left) that this car really drives at this speed (cm/s) when its wheels stand still at this steering byte. No test may take that number from the program."""
        state = car_model.new(v=speed, pull=self.habits["pull"], bend=self.steer_left if steer < 0x80 else self.steer_right, grip=self.habits["grip"])
        for _ in range(60):
            state = car_model.step(dict(state, v=speed), steer, 0x80, STEP)
        before = state["th"]
        return (car_model.step(dict(state, v=speed, down=1e9, free=1e9), steer, 0x80, STEP)["th"] - before) / (speed * STEP) if speed > 0 else 0.0

    def middle(self) -> tuple[float, float]:
        """Returns where the middle of the car is (cm)."""
        return self.car["x"] + MIDDLE * math.cos(self.car["th"]), self.car["y"] + MIDDLE * math.sin(self.car["th"])


# =====================================================================
# THE DRIVER, AND A FILM
# =====================================================================


def new_driver(gear: int | None = None):
    """Returns the real driver of the program, race_driver.RaceDriver, as it is after the program was started. gear: a fixed one, like the keys 1 to 6. None = automatic.

    lane.py keeps one number for the whole program: the tilt of the camera. So every race needs a process of its own, or it begins with the tilt of the one before.
    """
    import race_driver                                              # race_car/ must be on the path
    return race_driver.RaceDriver(auto=True) if gear is None else race_driver.RaceDriver(gear=gear)


def make_film(file: Path, board: Board, seconds: float = 12.0, speed: float = 20.0, rate: float = 26.0) -> None:
    """Writes a film as the camera would make it on a drive along the middle of the road. speed in cm/s, rate in pictures per second."""
    camera = Camera(board, np.random.default_rng(1))
    film = cv2.VideoWriter(str(file), cv2.VideoWriter_fourcc(*"mp4v"), rate, (640, 360))
    for k in range(int(seconds * rate)):
        place = int(max(k / rate - 1.5, 0.0) * speed / board.step) % board.n                # it stands for the first 1.5 seconds
        film.write(camera.picture(*board.mid[place], board.way[place]))
    film.release()


def full_speed() -> None:
    """Windows slows down a program without a window to save power. Not this one."""
    class Power(ctypes.Structure):
        """The structure PROCESS_POWER_THROTTLING_STATE of Windows."""
        _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]
    if hasattr(ctypes, "windll"):
        kernel, off = ctypes.windll.kernel32, Power(1, 1, 0)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetProcessInformation(ctypes.c_void_p(kernel.GetCurrentProcess()), 4, ctypes.byref(off), ctypes.sizeof(off))
