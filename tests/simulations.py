"""The simulated drives of the tests. SIMULATION: a drawn board and a computed car, never a result of the real car.

    RUN = background(whole_run, 4113, "rectangle", 20.0)        in a test file, at the top: the drive begins in another process, the tests go on
    RUN.result()                                                in a test: waits until the drive is done and returns what happened

unittest reads all test files before it runs the first test. So the drives are worked out in the background, PROCESSES at the same time,
while the quick tests run. The functions here return plain values only, because they run in other processes. Every drive gets a new process:
the program keeps the tilt of its camera for as long as it is open, and no drive may know it from the one before."""

import functools
import math
import os
import sys
from concurrent.futures import Future, ProcessPoolExecutor

import cv2
import numpy as np

import helpers  # sets the paths for the next three
import lane
import race_driver
import sim

# =====================================================================
# CONSTANTS
# =====================================================================

PROCESSES = int(os.environ.get("EX4_PROCESSES") or min(6, os.cpu_count() or 1))     # so many drives at the same time
ON_DEMAND = bool(os.environ.get("EX4_ON_DEMAND"))                                   # planted_bugs.py runs single tests: then a drive only begins when a test asks for it
CROOKED = math.radians(12)          # so much the car is turned in drive_from_the_side
PIECE_S = 0.25                      # a drive goes on in pieces of this length until something has happened (s)
WARM_S = helpers.race_car.WARM_S    # the longest warm-up lap (s), from the program itself
RACE_S = helpers.race_car.RACE_S    # a race (s)
THROWN_CM, THROWN = 10.0, 0.6       # a hit from the side: so far (cm) and so far round (radians) it throws the car
FASTER = 5                          # the gear in which a car drives that has been on its road for some laps
SAMPLES = 200                       # two roads are compared at so many places of the lap
PIECE_CM = 60.0                     # so much road the car uses at the same time: what it sees, and what it drives in the next second

# =====================================================================
# IN OTHER PROCESSES
# =====================================================================


class Drive:
    """One simulated drive in another process."""

    def __init__(self, job, arguments: tuple, more: dict) -> None:
        """Begins the drive at once, or with ON_DEMAND when its result is wanted for the first time."""
        self.begin = lambda: workers().submit(job, *arguments, **more)
        self.future: Future | None = None if ON_DEMAND else self.begin()

    def result(self):
        """Waits for the end of the drive and returns what it returned. A mistake in the program during the drive is raised here again."""
        self.future = self.future or self.begin()
        return self.future.result()


@functools.lru_cache(maxsize=1)
def workers() -> ProcessPoolExecutor:
    """Starts the processes when they are needed for the first time."""
    return ProcessPoolExecutor(PROCESSES, max_tasks_per_child=1)


def background(job, *arguments, **more) -> Drive:
    """Begins a simulated drive in another process and returns at once. result() of what it returns waits for the end."""
    return Drive(job, arguments, more)


def new_race(seed: int, shape: str, tight: bool = False, reverse: bool = False, run_on: float = 0.0, **more) -> sim.Race:
    """Puts a car on a board. Its driver is the real one, just as it is when the program was started: with the automatic gear. run_on: see sim.Board. more: see sim.Race."""
    cv2.setNumThreads(1)                                            # one drive = one core
    sim.full_speed()
    return sim.Race(sim.Board(seed, shape, tight, reverse, run_on), sim.new_driver(), seed, **more)


# =====================================================================
# WHOLE RUNS
# =====================================================================


def whole_run(seed: int, shape: str, race_s: float = 0.0, *, straight: float | None = None, slow: bool | None = None, watch: bool = False, **more) -> dict:
    """The warm-up lap, and then so many seconds of the race. Returns everything that the tests want to know about it.

    straight: the car is put down where the road is straight for only so many cm. slow: True or False = the car that answers to the steering slowest or quickest.
    watch: also write down which files are opened. more: see new_race.
    """
    race = new_race(seed, shape, **more)
    if slow is not None:
        race.habits.update({name: sim.HABITS[name][slow] for name in ("dead", "wheels")})
    if straight is not None or slow is not None:
        race.put(race.place if straight is None else race.board.before_bend(straight))
    race.start()
    race.run(0.5)                                                   # what Python loads late, it has loaded now
    files, watching = [], [watch]
    sys.addaudithook(lambda event, details: files.append(str(details[0])) if watching[0] and event == "open" else None)
    race.run(WARM_S, word="RACE")
    out = dict(board=f"{shape} {seed}", closed=race.command[2] == "RACE", warm_up=race.t, true_tilt=race.eye["lens"][4], tilt=lane.LENS[4],
               true_delay=race.habits["dead"] + race.habits["wheels"], delay=race.driver.lane.car.delay + race_driver.LAG)
    if out["closed"]:
        out.update(road_facts(race))
        begin, before = race.t, race.laps
        race.run(race_s)
        out.update(race_s=race.t - begin, race_laps=race.laps - before)
    watching[0] = False
    race.driver.stop()
    out.update(end=race.end, lap_times=race.lap_times, outs=race.outs, needless=needless_backs(race), story=race.story(), files=files,
               commands=[q[1:] for q in race.commands], ages=race.ages, stopped=race.driver.act(race.clock + race.t))
    race.driver.forget()                                            # the key N
    return dict(out, left=what_is_left(race.driver))


def road_facts(race: sim.Race) -> dict:
    """How good is the road that the car believes in now? size: so much too large its map is (1 = right). worst: see worst_piece. mean, most: the whole map at once, see lay_on (cm)."""
    true, own = complex_line(race.board.mid), race.driver.lane.fine[0]
    mean, most, turn, shift = lay_on(own, true)
    return dict(size=1 / abs(turn), worst=worst_piece(turn * own + shift, true), mean=mean, most=most)


def needless_backs(race: sim.Race) -> list[float]:
    """Returns the moments (s) when the car began to roll back although its middle had not been over a solid line within the last second."""
    begins = [b[0] for a, b in zip(race.commands, race.commands[1:]) if b[3] == "BACK" and a[3] != "BACK"]
    return [t for t in begins if max((beyond(race.board, q) for q in race.path if t - 1.0 < q[0] <= t), default=-9.0) < 0]


def beyond(board: sim.Board, pose: tuple) -> float:
    """Returns how far the middle of a car is over a solid line (cm). Less than 0 = it is on the road. pose: an entry of sim.Race.path."""
    _, x, y, way, _ = pose
    middle = np.array([x + sim.MIDDLE * math.cos(way), y + sim.MIDDLE * math.sin(way)])
    i = int(np.hypot(*(board.mid - middle).T).argmin())
    side = float((middle - board.mid[i]) @ board.normal[i])
    return abs(side) - float((board.half_left if side > 0 else board.half_right)[i])


def what_is_left(driver) -> dict:
    """Returns everything about a road that this driver still knows."""
    known = driver.seen_map() or {}
    return dict(dashes=len(driver.lane.p), lap=driver.lane.ring, track=driver.lane.track, known=driver.known, plans=driver.plans, lessons=driver.care, laps=float(driver.laps),
                map=[name for name in ("mid", "line", "dots", "pieces") if known.get(name) is not None and len(known[name])])


# =====================================================================
# DRIVES FOR TC-DRV: what does the driver decide?
# =====================================================================


def drive_without_pictures(seed: int, shape: str) -> dict:
    """The car drives for 3 seconds, then the camera is dead. Returns (seconds since the last picture, throttle) of every command after that."""
    race = new_race(seed, shape)
    race.start()
    race.run(3.0)
    before = [q[2] for q in race.commands]
    race.view = "none"
    race.run(2.0)
    return dict(before=before, after=[(t - race.t_looked, gas) for t, _, gas, _ in race.commands if t > race.t_looked])


def drive_without_a_road(seed: int, shape: str, seconds: float) -> dict:
    """The car drives normally for some seconds (0 = not at all), then there is only empty floor. Returns the throttle, the words and how far it went."""
    race = new_race(seed, shape)
    race.referee = False
    race.put(0)                                                     # point 0 is the straightest place of the board
    race.view = "road" if seconds else "floor"
    race.start()
    race.run(seconds)
    race.view = "floor"
    begin, x, y = race.t, race.car["x"], race.car["y"]
    race.run(10.0)
    after = [q for q in race.commands if q[0] >= begin]
    return dict(throttle=[(t - begin, gas) for t, _, gas, _ in after], words=[q[3] for q in after],
                far=math.hypot(race.car["x"] - x, race.car["y"] - y), speed=race.car["v"])


def drive_from_the_side(seed: int, shape: str, side: int) -> list[int]:
    """The car stands 2 cm left (side = 1) or right (-1) of the middle of a straight and is turned the same way. Returns its steering bytes in the first second."""
    race = new_race(seed, shape)
    race.put(0, 2.0 * side, CROOKED * side)
    race.start()
    race.run(1.0)
    return [steer for _, steer, gas, _ in race.commands if gas > helpers.STOP]


def throw_off(seed: int, shape: str, side: int) -> dict:
    """In the race something hits the car: it lies beside the road and looks away from it. side: 1 = to the left, -1 = to the right. Returns how it goes on."""
    race = new_race(seed, shape)
    race.start()
    race.run(WARM_S, word="RACE")
    out = dict(raced=race.command[2] == "RACE", before=race.story())
    if out["raced"]:
        race.run(2.0)
        race.referee = False
        race.throw(side * THROWN_CM, side * THROWN)
        hit, most, on_again = race.t, -9.0, None
        while race.t < hit + 12.0:
            race.run(0.05)
            most = max(most, race.beyond) if on_again is None else most
            if on_again is None and most > 0 and not race.out and race.command[2] == "RACE":
                on_again = race.t - hit
        out.update(most=most, on_again=on_again, words=[q[3] for q in race.commands if q[0] > hit], beyond=race.beyond, story=race.story())
    return out


def correct_tilt(seed: int, shape: str, learned: tuple, sure: float, corrections: tuple) -> list[tuple[list, list]]:
    """The car drives for 2 seconds. Then, for every correction (so much higher the camera looks, so many times longer all distances are): it believes that it has

    learned these three numbers about its steering and is so sure of them, and the tilt is corrected. Returns the three numbers after each, and how unsure it is of them.
    """
    race = new_race(seed, shape)
    race.start()
    race.run(2.0)
    own, out = race.driver.lane, []
    for higher, longer in corrections:
        own.car.X[5:8] = learned
        own.car.P[range(5, 8), range(5, 8)] = sure
        own.tilted(higher, longer)
        out.append((own.car.X[5:8].tolist(), np.diag(own.car.P)[5:8].tolist()))
    return out


# =====================================================================
# DRIVES FOR TC-MEM: what does the car remember?
# =====================================================================


def lift_car(seed: int, shape: str) -> dict:
    """The car has learned the road. Then a hand puts it half a lap further on and nobody tells the driver. Returns how wrong it is about its place."""
    race = new_race(seed, shape)
    race.start()
    race.run(WARM_S, word="RACE")
    out = dict(raced=race.command[2] == "RACE", before=race.story())
    if out["raced"]:
        where = place_of(race)
        race.run(2.0)
        out["wrong_before"] = wrong_by(race, *where)
        race.put(race.place + race.board.n // 2)
        out["wrong"] = []                                           # (laps since it was put down, cm)
        while race.laps < 1.25 and race.end is None:
            race.run(PIECE_S)
            out["wrong"].append((race.laps, wrong_by(race, *where)))
        out["story"] = race.story()
    return out


def start_again(seed: int, shape: str) -> dict:
    """The car learns the road, races for 4 seconds and stops. A hand puts it down half a lap further on, then comes G, without N before it.

    Returns how far it drove until it raced again, and how wrong it was about its place all along the next 4 seconds.
    """
    race = new_race(seed, shape)
    race.start()
    race.run(WARM_S, word="RACE")
    out = dict(raced_before=race.command[2] == "RACE", before=race.story())
    if out["raced_before"]:
        where = place_of(race)
        race.run(4.0)
        race.driver.stop()
        race.end = None
        race.put(race.place + race.board.n // 2)
        race.start()
        race.run(WARM_S, laps=1, word="RACE")
        out.update(raced=race.command[2] == "RACE", laps_until=race.laps, wrong=[])
        until = race.t + 4.0
        while race.t < until and race.end is None:
            race.run(PIECE_S)
            out["wrong"].append(wrong_by(race, *where))
        out.update(end=race.end, story=race.story())
    return out


def other_board(first_seed: int, first_shape: str, seed: int, shape: str) -> dict:
    """The car has raced on one road, in a higher gear than the first one, and stops. Then another board lies there, and comes G. Nobody pressed N.

    Returns when the car has learned the new road instead of the old one, how good it is, and in which gear the car drives on it.
    """
    race = new_race(first_seed, first_shape)
    race.start()
    race.run(WARM_S, word="RACE")
    out = dict(raced_before=race.command[2] == "RACE", before=race.story())
    if not out["raced_before"]:
        return out
    driver = race.driver
    driver.set_gear(FASTER)                                         # by itself it gets there too, but only after some clean laps
    race.run(1.0)
    driver.stop()
    old, out["gear_before"] = driver.known[0], driver.gear
    race.end = None
    race.lay(sim.Board(seed, shape))
    race.put(0)
    race.start()
    begin = race.t
    while driver.known[0] is old and race.t < begin + WARM_S and race.end is None:
        race.run(PIECE_S)
    out.update(noticed=driver.known[0] is not old, seconds=race.t - begin, gear=driver.gear, first_gear=race_driver.FIRST, end=race.end, laps=race.laps)
    if out["noticed"]:
        race.run(1.0)
        out.update(road_facts(race), end=race.end)
    return dict(out, story=race.story())


def drive_twice(first_seed: int, first_shape: str, seed: int, shape: str) -> tuple[list, list]:
    """A driver drives on one board for 8 seconds, then comes the key N, then another board. A new driver does only the second drive. Returns the commands of both on it.

    How the camera is tilted belongs to the car and not to the road. The key N does not forget it, so both begin with the same tilt.
    """
    first = new_race(first_seed, first_shape)
    first.start()
    first.run(8.0)
    first.driver.stop()
    first.driver.forget()                                           # the key N
    tilt, commands = list(lane.LENS), []
    for used in (True, False):
        lane.LENS[:] = tilt
        race = sim.Race(sim.Board(seed, shape), first.driver if used else sim.new_driver(), seed)
        race.clock += 100.0                                         # for both the same, and later than the first drive: a clock never goes back
        race.start()
        race.run(4.0)
        commands.append(race.commands)
    return commands[0], commands[1]


# =====================================================================
# HELPERS
# =====================================================================


def complex_line(points: np.ndarray) -> np.ndarray:
    """Returns points as complex numbers: then a turn and a size are one multiplication, and a shift is an addition."""
    return points[:, 0] + 1j * points[:, 1]


def along(line: np.ndarray, share: np.ndarray) -> np.ndarray:
    """Returns the points of a closed line at these shares of the lap (0 = its first point, 1 = the same point again)."""
    closed = np.r_[line, line[:1]]
    cm = np.r_[0.0, np.cumsum(np.abs(np.diff(closed)))]
    at = share % 1.0 * cm[-1]
    return np.interp(at, cm, closed.real) + 1j * np.interp(at, cm, closed.imag)


def lay_on(own: np.ndarray, true: np.ndarray) -> tuple[float, float, complex, complex]:
    """Lays the road that the car believes in on the true one, both closed lines of complex numbers.

    The car's map begins where the car stood. And it may be a bit too large or too small: the car cannot know how high its camera sits today.
    So it is turned, moved and stretched until it fits best. Returns how far apart the two still are at the same share of the lap, mean and most (cm),
    then the factor and the shift that bring the car's map onto the board.
    """
    share = np.arange(SAMPLES) / SAMPLES
    mine, best = along(own, share), (math.inf,)
    for begin in np.arange(0.0, 1.0, 0.5 / SAMPLES):
        there = along(true, begin + share)
        turn = complex(np.vdot(mine - mine.mean(), there - there.mean()) / np.vdot(mine - mine.mean(), mine - mine.mean()).real)
        apart = np.abs(turn * (mine - mine.mean()) - (there - there.mean()))
        if apart.mean() < best[0]:
            best = float(apart.mean()), float(apart.max()), turn, complex(there.mean() - turn * mine.mean())
    return best


def worst_piece(laid: np.ndarray, true: np.ndarray) -> float:
    """Lays every stretch of PIECE_CM of the believed road on the true one by itself. Returns how far the worst of them lies beside it at its worst point (cm).

    The car finds its place by what it sees around it. So a map that is bent a little over a whole lap does no harm. A stretch with a wrong shape does.
    """
    step = float(np.abs(np.roll(laid, -1) - laid).mean())
    points, worst = int(PIECE_CM / step), 0.0
    for begin in range(0, len(laid), max(points // 6, 1)):
        piece = laid[(begin + np.arange(points)) % len(laid)]
        for _ in range(10):                                         # turned and moved until it does not get any better
            near = true[np.abs(piece[:, None] - true).argmin(1)]
            turn = complex(np.vdot(piece - piece.mean(), near - near.mean()))
            piece = turn / abs(turn) * (piece - piece.mean()) + near.mean()
        worst = max(worst, float(np.abs(piece[:, None] - true).min(1).max()))
    return worst


def place_of(race: sim.Race) -> tuple[complex, complex]:
    """Returns the factor and the shift that bring the map of this car onto its board."""
    return lay_on(race.driver.lane.fine[0], complex_line(race.board.mid))[2:]


def wrong_by(race: sim.Race, turn: complex, shift: complex) -> float:
    """Returns how far the place where the car thinks it is lies from its true place (cm). Infinite while it does not know."""
    own = race.driver.lane
    if own.ring is None:
        return math.inf
    _, x, y, _, _ = race.path[-1]
    return abs(turn * complex(own.X[0], own.X[1]) + shift - complex(x, y))
