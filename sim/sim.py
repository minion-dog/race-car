"""The simulated world of the tests: a made-up board, a car and the camera on it. SIMULATION: nothing here is a result of the real car.

    board = Board(4101, "oval")                 a board made from a seed (boards.py). The program never gets it, it only sees pictures
    race = Race(board, driver, seed=1)          the car stands somewhere on the road, facing along it
    race.start()                                the driver looks while the car stands, then G
    race.run(120, word="RACE")                  the warm-up lap: until the driver says RACE, but at most 120 seconds
    race.run(60)                                60 seconds of simulated time: a busy laptop changes nothing
    print(race.story())                         what happened

Like the real car (measured 24-25 Dec 2026): how it steers and speeds up, how much speed a bend costs, how late it answers and when its
tyres slip (car_model.py), the lens of the camera, its shutter that smears a picture while the car moves, its nodding, and its clock with
the pictures that come late or never. Every race gets a slightly different car and camera, because none is exactly as measured, and the
car is a bit stronger or weaker from second to second.
Not like the real car: far away the pictures are sharper than the real ones, no reflections, no people, no other cars, no bumps in the floor."""

import ctypes
import math
from pathlib import Path

import cv2
import numpy as np

import boards
import car_model
import view2

# =====================================================================
# CONSTANTS
# =====================================================================

LENS = (290.0, 0.50, 322.0, 180.0, 0.0210, -0.0170, 3.75)   # zoom, bend of the lens, middle column and row, tilt and roll (radians), height (cm)
WALL_ZOOM = 284.0                   # the walls have their own zoom: in the turning test of the real car a full circle read 360 degrees
AHEAD, MIDDLE = 3.0, 1.9            # from the rear axle to the camera and to the middle of the car (cm)
SCALE = 10.0                        # pixels per cm of the painted board
TOP = 196                           # first picture row with floor; above it the camera sees walls
WALL = 3600                         # columns of the painted walls, all the way round the room
STEP = 0.005                        # one step of the simulation (s)
STAND_S = 2.0                       # so long the car stands in the picture before G: nobody is faster at the keyboard
ACT_S = 0.04                        # the program sends a command after every picture, and one more when the last is this old (s)
LOST_S = 0.5                        # race_car.py takes the throttle off when no picture was looked at for this long (s)
STILL_S = 3.0                       # standing still for this long ends a race (s)
STRAIGHT = 0.02                     # a road that bends less than this counts as straight (1/cm; it is a radius of 50 cm)

# This car, in every race a bit different (a range = something in between). The strengths are measured against the table BEND in car_model.py
LEFT = RIGHT = (1.00, 1.09)         # how strongly it turns to the left and to the right
POWER = (0.84, 1.02)                # battery and floor
HABITS = dict(dead=(0.11, 0.16), wheels=(0.02, 0.06), grip=(300, 500), dead_gas=(0.13, 0.17), down=(0.19, 0.27), rub=(0.85, 1.2))     # see car_model.new
WANDER, PLAY = 0.05, 0.0025         # see car_model.new

# The camera moves with the car
SHUTTER = (0.006, 0.012)            # so long it is open for a picture (s), one number for a race. What moves in this time is smeared
SMEAR = (0.06, 0.16, 0.36)          # a smeared picture is the mean of 1 to 4 sharp ones: one more for each of these ways that the car drives in this time (cm)
NOD, NOD_S = 0.0035, 0.08           # it nods up and down by about this angle (radians), and after so long the next nod is a new one (s)
NOD_V = 15.0                        # from this speed on it nods as much as that; a standing car does not nod (cm/s)
NOD_STEP = 0.0015                   # the floor is worked out for every nod in steps of this angle (radians)

# The clock of the camera, from 4868 pictures of three real drives: 30 pictures a second, but of every six the last one is never sent
PICTURE_S = 1 / 30
LATE_S = (0.006, 0.002, 0.007, 0.004, 0.042, None)                  # so late are six pictures in a row (s), give or take SHAKE_S
SHAKE_S = 0.002
MEAN_LATE_S = sum(LATE_S[:5]) / 5   # the dead times of the car were measured with these pictures: so much of them is not the car but the camera
LONG_GAPS = (0.11,) * 23 + (0.36, 0.49, 1.26)                       # 26 times in 22758 pictures nothing came for so long (s)
LONG_CHANCE = 26 / 22758 * 5 / 6
LOOK_S = (0.008, 0.009, 0.010, 0.011, 0.013, 0.015, 0.016, 0.020, 0.025, 0.037)     # so long Race Car 5 looks at one picture (s): 10 values for 8413 pictures of its real drives

# =====================================================================
# THE BOARD
# =====================================================================


class Board:
    """A made-up board and the direction in which it is driven."""

    def __init__(self, seed: int, shape: str = "free", tight: bool = False, reverse: bool = False, **more):
        """seed, shape, tight and more: see boards.make. reverse: drive the other way round."""
        made = boards.make(seed, shape, tight, **more)
        mid, left, right = made["mid"], made["left"], made["right"]
        if reverse:
            mid, left, right = mid[::-1], right[::-1], left[::-1]
        self.mid, self.left, self.right, self.dash, self.size = mid, left, right, made["dash"], made["size"]
        self.n = len(mid)
        self.step = boards.mean_step(mid)                           # from one point of the middle line to the next (cm)
        self.lap = self.n * self.step
        way = np.roll(mid, -4, 0) - np.roll(mid, 4, 0)
        self.way = np.arctan2(way[:, 1], way[:, 0])                 # direction of the road
        self.normal = np.stack([-np.sin(self.way), np.cos(self.way)], 1)                    # to the left of it
        self.half_left = np.array([np.hypot(*(left - q).T).min() for q in mid])             # from the middle to the solid lines (cm)
        self.half_right = np.array([np.hypot(*(right - q).T).min() for q in mid])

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

    def __init__(self, board: Board, rng: np.random.Generator, lens: tuple = LENS, look: dict | None = None, wall_zoom: float = WALL_ZOOM, shutter: float = 0.0):
        """look: how the board looks (view2.PLAIN or view2.choose). shutter: so long it is open for one picture (s)."""
        look = dict(view2.PLAIN) if look is None else look
        self.rng, self.lens, self.wall_zoom, self.shutter = rng, lens, wall_zoom, shutter
        self.board = view2.paint(board, look, SCALE)
        self.outside = tuple(self.board[:300].mean((0, 1)))         # behind the painted part the floor goes on in its own colour
        self.floors: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        v, u = np.mgrid[0:TOP, 0:640].astype(float)
        ahead, left, _ = rays(u, v, (wall_zoom, *lens[1:]))
        self.turn = np.float32(np.arctan2(left, ahead) / (2 * math.pi) * WALL)
        self.row = np.float32(v)
        self.walls = self.paint_walls()
        self.noise = [np.repeat(rng.normal(0, look["noise"], (360, 640, 1)), 3, 2).astype(np.int16) for _ in range(8)]
        self.blur = (3 if look["blur"] <= 0.7 else 5,) * 2, look["blur"]

    def paint_walls(self) -> np.ndarray:
        """Returns the walls of the room, unrolled: one column for every tenth of a degree, twice around."""
        coarse = np.float32(self.rng.uniform(40, 220, (4, 72)))     # furniture, doors, windows: something new every 5 degrees
        once = cv2.resize(np.concatenate([coarse, coarse[:, :1]], 1), (WALL, TOP), interpolation=cv2.INTER_LINEAR)
        return np.uint8(np.concatenate([once, once], 1))

    def picture(self, x: float, y: float, way: float, speed: float = 0.0, bend: float = 0.0, nod: float = 0.0) -> np.ndarray:
        """Returns the camera picture (360 x 640, colour) of a car whose rear axle is at x, y (cm) and which looks along way (radians).

        speed (cm/s) and bend (1/cm): how it moves while the shutter is open. nod: so much further up than usual the camera looks (radians).
        """
        cm = speed * self.shutter                                   # so far the car drives in this time; x, y and way are its place in the middle of it
        n = 1 + sum(abs(cm) > q for q in SMEAR)
        for i in range(n):
            ahead = cm * ((i + 0.5) / n - 0.5)
            th = way + bend * ahead
            sharp = self.sharp(x + ahead * math.cos(th), y + ahead * math.sin(th), th, nod)
            out = cv2.addWeighted(out, i / (i + 1), sharp, 1 / (i + 1), 0) if i else sharp                 # the mean of all until now
        out[TOP:] = cv2.GaussianBlur(out[TOP:], *self.blur)
        return cv2.add(out, self.noise[int(self.rng.integers(8))], dtype=cv2.CV_8U)

    def sharp(self, x: float, y: float, way: float, nod: float) -> np.ndarray:
        """Returns the picture of one moment, without any blur and noise."""
        c, s = math.cos(way), math.sin(way)
        ahead, left = self.floor(round(nod / NOD_STEP))
        px = cv2.addWeighted(ahead, c, left, -s, (x + AHEAD * c + view2.EDGE) * SCALE)
        py = cv2.addWeighted(ahead, s, left, c, (y + AHEAD * s + view2.EDGE) * SCALE)
        ground = cv2.remap(self.board, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=self.outside)
        column = self.turn + np.float32((way / (2 * math.pi) % 1.0) * WALL + WALL / 2)      # the walls are painted twice round: this is never beyond their ends
        walls = cv2.remap(self.walls, column, self.row - np.float32(nod * self.wall_zoom), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return np.concatenate([cv2.cvtColor(walls, cv2.COLOR_GRAY2BGR), ground])

    def floor(self, nod: int) -> tuple[np.ndarray, np.ndarray]:
        """Returns the point of the floor that every point of the lower part of the picture shows: ahead and to the left, in pixels of the painted board. nod: in steps of NOD_STEP."""
        if nod not in self.floors:
            v, u = np.mgrid[TOP:360, 0:640].astype(float)
            lens = (*self.lens[:4], self.lens[4] + nod * NOD_STEP, *self.lens[5:])
            self.floors[nod] = tuple(np.float32(q * SCALE) for q in floor_of(u, v, lens))
        return self.floors[nod]


# =====================================================================
# THE RACE
# =====================================================================


class Race:
    """One car on one board. The driver gets pictures and gives commands, exactly as race_car.py does it, but in simulated time."""

    def __init__(self, board: Board, driver, seed: int = 1, look: dict | None = None, exact_camera: bool = False):
        """driver: see new_driver. exact_camera: the lens is just as measured, so every wrong cm is a mistake of the program."""
        rng = np.random.default_rng([seed, 1])
        self.driver, self.rng, self.seed = driver, rng, seed
        self.steer_left, self.steer_right = rng.uniform(*LEFT), rng.uniform(*RIGHT)
        self.power = rng.uniform(*POWER)
        self.throttle_error = int(rng.choice((-1, 0, 0, 1)))
        own = np.random.default_rng([seed, 3])
        self.habits = {name: own.uniform(*between) for name, between in HABITS.items()}
        self.habits.update(wander=WANDER, play=PLAY, rng=np.random.default_rng([seed, 4]))
        self.shake = np.random.default_rng([seed, 5])               # the random numbers of everything that moves the camera or its clock
        lens, wrong = list(LENS), 0.0 if exact_camera else 1.0      # the camera is never exactly as measured
        lens[0] *= 1 + wrong * rng.normal(0, 0.01)
        lens[4] += wrong * rng.normal(-0.003, 0.007)                # the tilt was between 0.011 and 0.031 in the real drives
        lens[6] *= 1 + wrong * rng.normal(0, 0.015)
        self.eye = dict(lens=tuple(lens), look=look, wall_zoom=WALL_ZOOM * (1 + wrong * rng.normal(0, 0.02)), shutter=self.shake.uniform(*SHUTTER))
        self.view = "road"                                          # road: normal. floor: the road is gone from the picture. none: no pictures come
        self.t, self.clock = 0.0, 1000.0                            # seconds since the start; the driver's clock does not begin at 0
        self.n_picture, self.next_picture, self.next_act = int(self.shake.integers(len(LATE_S))), 0.0, 0.0
        self.t_looked, self.ready = 0.0, 0.0                        # when the last picture arrived that the driver has looked at; when it is done with the one it looks at now
        self.commands: list[tuple] = []                             # (time, steering byte, throttle byte, word)
        self.ages: list[float] = []                                 # and for every command: so old was the newest picture that the driver had looked at (s)
        self.path: list[tuple] = []                                 # (time, x, y, direction, speed) for every picture the driver looked at
        self.end: str | None = None                                 # why the race is over
        self.referee = True                                         # False: the race goes on, also beside the road and with a standing car
        self.lay(board)
        self.put(int(rng.integers(board.n)), rng.uniform(-2.5, 2.5), math.radians(rng.uniform(-6, 6)))

    # ---- what a test can do

    def lay(self, board: Board) -> None:
        """Lays this board on the floor of the same room, before the same car. After that the car must be put on it."""
        self.board, self.camera = board, Camera(board, np.random.default_rng([self.seed, 2]), **self.eye)

    def put(self, place: int, side: float = 0.0, angle: float = 0.0) -> None:
        """Puts the car on the road by hand: at point `place` of the middle line, side cm left of it, turned by angle. Nobody tells the driver.

        Its dead times are shorter than the measured ones by MEAN_LATE_S: here the pictures come late by themselves.
        """
        way = float(self.board.way[place % self.board.n]) + angle
        x, y = self.board.mid[place % self.board.n] + side * self.board.normal[place % self.board.n] - MIDDLE * np.array([math.cos(way), math.sin(way)])
        own = dict(self.habits, **{q: self.habits[q] - MEAN_LATE_S for q in ("dead", "dead_gas")})
        self.car = car_model.new(float(x), float(y), way, power=self.power, **own)
        self.place, self.side, self.off_most, self.still, self.nod = place % self.board.n, side, abs(side), 0.0, 0.0
        self.driven, self.lap_from, self.t_lap, self.lap_times = 0.0, 0.0, self.t, []

    def start(self) -> None:
        """The car stands for a while and the driver looks (is the road bright or dark?), then G."""
        self.command, self.coming, self.newest, self.looking = (0x80, 0x80, "STOP"), [], None, None
        for _ in range(int(STAND_S * 29)):
            self.driver.wait(self.shot(*self.pose()), self.clock + self.t)
            self.clock += 1 / 29
        self.driver.start()

    def run(self, seconds: float = 60.0, laps: int | None = None, word: str | None = None) -> "Race":
        """Drives on for some seconds, or until so many whole laps are done, or until the driver says this word.

        It ends at once when the car leaves the road or stands still.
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
        return "%s after %.1f s and %.2f laps, at x %.0f y %.0f cm, %+.1f cm beside the middle, word %s; whole laps (s): %s" % (
            what, self.t, self.laps, x, y, self.side, self.command[2], laps)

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
                self.coming.append((self.t + max(late + shake, 0.0), self.t, self.pose()))
        while self.coming and self.t >= self.coming[0][0]:
            self.newest = self.coming.pop(0)

    def driver_step(self) -> None:
        """The driver looks at a picture (that takes a while) and gives a command right after it, and another one when no picture comes for a while.

        Nobody tells it when a picture was taken. It only knows when it arrived.
        """
        if self.looking is not None and self.t >= self.ready:
            arrived, taken, pose = self.looking
            self.driver.see(self.shot(*pose), self.clock + arrived)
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
        self.car["bend"] = self.steer_left if steer < 0x80 else self.steer_right
        self.car = car_model.step(self.car, steer, gas + self.throttle_error if gas > 0x80 else gas, STEP)
        x, y = self.middle()
        near = (self.place + np.arange(-14, 26)) % self.board.n
        j = int(np.argmin((self.board.mid[near, 0] - x) ** 2 + (self.board.mid[near, 1] - y) ** 2))
        self.driven += (j - 14) * self.board.step
        self.place = int(near[j])
        self.side = float((np.array([x, y]) - self.board.mid[self.place]) @ self.board.normal[self.place])
        self.off_most = max(self.off_most, abs(self.side))
        self.still = self.still + STEP if abs(self.car["v"]) < 0.5 else 0.0
        if self.driven - self.lap_from >= self.board.lap:
            self.lap_times.append(self.t - self.t_lap)
            self.t_lap, self.lap_from = self.t, self.lap_from + self.board.lap
        half = self.board.half_left if self.side > 0 else self.board.half_right
        if not self.referee:
            return
        if abs(self.side) > half[self.place]:                       # the middle of the car is over the line: half of the car is outside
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

    def middle(self) -> tuple[float, float]:
        """Returns where the middle of the car is (cm)."""
        return self.car["x"] + MIDDLE * math.cos(self.car["th"]), self.car["y"] + MIDDLE * math.sin(self.car["th"])


# =====================================================================
# THE DRIVER, ONE RACE IN A PROCESS OF ITS OWN, AND A FILM
# =====================================================================


def new_driver(gear: int | None = None):
    """Returns the real driver of the program, race_driver.RaceDriver, as it is after the program was started. gear: a fixed one, like the keys 1 to 6. None = automatic."""
    import race_driver                                              # race_car/ must be on the path
    return race_driver.RaceDriver(auto=True) if gear is None else race_driver.RaceDriver(gear=gear)


def race(seed: int, shape: str, tight: bool = False, reverse: bool = False, look: dict | None = None, gear: int | None = None,
         seconds: float = 60.0, laps: int | None = None, warm_up: float = 0.0, straight: float | None = None) -> dict:
    """Runs one whole race with the real program files as the driver. For process pools: only plain values go in and out.

    gear: see new_driver.
    seconds, laps: the race is over after so many seconds, or when so many whole laps are done.
    warm_up: first drive for at most so many seconds, until the driver says RACE. Only then the seconds of the race begin.
    straight: start at a place from which the road goes straight on for only about so many cm. Without it: anywhere.
    """
    cv2.setNumThreads(1)                                            # one race = one core
    full_speed()
    done = Race(Board(seed, shape, tight, reverse), new_driver(gear), seed, look)
    if straight is not None:
        done.put(done.board.before_bend(straight))
    done.start()
    if warm_up:
        done.run(warm_up, word="RACE")
        if done.end is None and done.command[2] != "RACE":
            done.end = "does not know the road when the warm-up is over"
    warm, laps_before = done.t, done.laps
    done.run(seconds, laps)
    words = [q[3] for q in done.commands]
    return dict(laps=done.laps, lap_times=done.lap_times, end=done.end, seconds=done.t, story=done.story(), lap=done.board.lap,
                own_laps=float(done.driver.laps), raced=words.count("RACE") / max(len(words), 1), warm_up=warm, race_laps=done.laps - laps_before)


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
