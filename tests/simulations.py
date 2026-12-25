"""The simulated drives of the tests. SIMULATION: a drawn board and a computed car, never a result of the real car.

    LAP = background(learn_lap, 5101, "bean")       in a test file, at the top: the drive begins in another process, the tests go on
    LAP.result()                                    in a test: waits until the drive is done and returns what happened

unittest reads all test files before it runs the first test. So the drives are worked out in the background, PROCESSES at the same time,
while the quick tests run. The functions here return plain values only, because they run in other processes."""

import cmath
import functools
import math
import os
import sys
from concurrent.futures import Future, ProcessPoolExecutor

import cv2
import numpy as np

import helpers  # sets the paths for the next three
import race_driver
import sim
import view2

# =====================================================================
# CONSTANTS
# =====================================================================

PROCESSES = int(os.environ.get("EX4_PROCESSES") or min(3, os.cpu_count() or 1))     # so many drives at the same time; more are faster, but only with wall power
CROOKED = math.radians(12)          # so much the car is turned in drive_from_the_side
MOST_LAPS = 1.9                     # after so many laps the car must have learned the whole road
PIECE_S = 0.25                      # a drive goes on in pieces of this length until something has happened (s)
WARM_S = helpers.race_car.WARM_S    # the longest warm-up lap (s), from the program itself
RACE_S = helpers.race_car.RACE_S    # a race (s)

# =====================================================================
# IN OTHER PROCESSES
# =====================================================================


@functools.lru_cache(maxsize=1)
def workers() -> ProcessPoolExecutor:
    """Starts the processes when they are needed for the first time."""
    return ProcessPoolExecutor(PROCESSES)


def background(job, *arguments, **more) -> Future:
    """Begins a simulated drive in another process and returns at once. result() of what it returns waits for the end."""
    return workers().submit(job, *arguments, **more)


def new_race(seed: int, shape: str, reverse: bool = False, exact_camera: bool = False) -> sim.Race:
    """Puts a car on a made-up board. Its driver is the real one, just as it is when the program was started: with the automatic gear."""
    cv2.setNumThreads(1)                                            # one drive = one core
    sim.full_speed()
    return sim.Race(sim.Board(seed, shape, reverse=reverse), sim.new_driver(), seed, exact_camera=exact_camera)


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


def drive_and_watch(seed: int, shape: str) -> dict:
    """A normal drive: the warm-up lap and 10 seconds of the race.

    Returns all commands, how old the newest picture was at each of them, and the names of all files that were opened on the way.
    """
    race = new_race(seed, shape)
    race.start()
    race.run(0.5)                                                   # what Python loads late, it has loaded now
    files, watch = [], [True]
    sys.addaudithook(lambda event, details: files.append(str(details[0])) if watch[0] and event == "open" else None)
    race.run(WARM_S, word="RACE")
    race.run(10.0)
    watch[0] = False
    race.driver.stop()
    return dict(commands=[q[1:] for q in race.commands], ages=race.ages, files=files, story=race.story(), stopped=race.driver.act(race.clock + race.t))


def measure_delay(seed: int, shape: str, slow: bool) -> dict:
    """The warm-up lap with the car that answers to the steering slowest, or quickest, of all cars in the simulator. Returns its true delay and the one that the driver found (s)."""
    race = new_race(seed, shape)
    dead, wheels = sim.HABITS["dead"][slow], sim.HABITS["wheels"][slow]                     # until the wheels begin to move, and how long they need then
    race.habits.update(dead=dead, wheels=wheels)
    race.put(race.place)                                            # the car with these habits
    race.start()
    race.run(WARM_S, word="RACE")
    return dict(true=dead + wheels, found=race.driver.lane.car.delay + race_driver.LAG, story=race.story())


# =====================================================================
# DRIVES FOR TC-MEM: what does the car remember?
# =====================================================================


def learn_lap(seed: int, shape: str, reverse: bool = False) -> dict:
    """The car drives until it says that it knows the whole road. Returns how well its memory fits the board, and what is left of it after the key N."""
    race = new_race(seed, shape, reverse, exact_camera=True)
    out = learn(race)
    if out["closed"]:
        lane, board = race.driver.lane, race.board
        turn, shift = lay_on_board(race)
        beside = np.abs((turn * lane.track[0] + shift)[:, None] - (board.mid[:, 0] + 1j * board.mid[:, 1])).min(1)
        out.update(lap=float(lane.ring), dashes=len(lane.track[0]), beside_mostly=float(np.median(beside)), beside_most=float(beside.max()),
                   lines=wrong_lines(race, turn, shift))
    race.driver.stop()
    race.driver.forget()                                            # the key N
    lane = race.driver.lane
    out.update(left=len(lane.p), left_track=lane.ring is not None or lane.track is not None, left_laps=float(race.driver.laps),
               left_map=len(race.driver.seen_map()["mid"]))
    return out


def lift_car(seed: int, shape: str) -> dict:
    """The car has learned the road. Then a hand puts it half a lap further on and nobody tells the driver. Returns how wrong it is about its place."""
    race = new_race(seed, shape, exact_camera=True)
    out = learn(race)
    if out["closed"]:
        turn, shift = lay_on_board(race)
        out["before"] = wrong_by(race, turn, shift)
        race.put(race.place + race.board.n // 2)
        out["after"] = []                                           # (laps since it was put down, cm)
        while race.laps < 1.25 and race.end is None:
            race.run(PIECE_S)
            out["after"].append((race.laps, wrong_by(race, turn, shift)))
        out["story"] = race.story()
    return out


def start_again(seed: int, shape: str) -> dict:
    """The car learns the road, races for 5 seconds and stops. A hand puts it down half a lap further on, then comes G, without N before it.

    Returns how far it drove until it raced again, and how wrong it was about its place all along the next lap.
    """
    race = new_race(seed, shape, exact_camera=True)
    race.start()
    race.run(WARM_S, word="RACE")
    out = dict(raced_before=race.command[2] == "RACE", before=race.story())
    if out["raced_before"]:
        turn, shift = lay_on_board(race)
        race.run(5.0)
        race.driver.stop()
        race.put(race.place + race.board.n // 2)
        race.start()
        race.run(WARM_S, laps=1, word="RACE")
        out.update(raced=race.command[2] == "RACE", laps_until=race.laps, wrong=[])
        while race.laps < out["laps_until"] + 1 and race.end is None:
            race.run(PIECE_S)
            out["wrong"].append(wrong_by(race, turn, shift))
        out.update(end=race.end, story=race.story())
    return out


def other_board(first_seed: int, first_shape: str, seed: int, shape: str) -> dict:
    """The car has raced on one road and stops. Then another board lies there, and comes G. Nobody pressed N. Returns how 60 seconds on it went."""
    race = new_race(first_seed, first_shape)
    race.start()
    race.run(WARM_S, word="RACE")
    out = dict(raced_before=race.command[2] == "RACE", before=race.story())
    race.driver.stop()
    race.end = None
    race.lay(sim.Board(seed, shape))
    race.put(0)
    race.start()
    race.run(RACE_S)
    return dict(out, end=race.end, laps=race.laps, story=race.story())


def drive_twice(first_seed: int, first_shape: str, seed: int, shape: str) -> tuple[list, list]:
    """A driver drives on one board for 8 seconds, then comes the key N, then another board. A new driver does only the second drive. Returns the commands of both on it."""
    first = new_race(first_seed, first_shape)
    first.start()
    first.run(8.0)
    first.driver.stop()
    first.driver.forget()                                           # the key N
    commands = []
    for driver in (first.driver, sim.new_driver()):
        race = sim.Race(sim.Board(seed, shape), driver, seed)
        race.clock += 100.0                                         # for both the same, and later than the first drive: a clock never goes back
        race.start()
        race.run(4.0)
        commands.append(race.commands)
    return commands[0], commands[1]


# =====================================================================
# HELPERS
# =====================================================================


def learn(race: sim.Race) -> dict:
    """Drives until the driver says that it knows the whole road, or until MOST_LAPS."""
    race.start()
    while race.driver.lane.ring is None and race.laps < MOST_LAPS and race.end is None:
        race.run(PIECE_S)
    return dict(closed=race.driver.lane.ring is not None, laps=race.laps, story=race.story(), true_lap=race.board.lap, true_dashes=len(race.board.dash))


def lay_on_board(race: sim.Race) -> tuple[complex, complex]:
    """The car has a map of its own, which begins where the car stood. Returns how it must be turned and moved to lie on the board.

    Points are complex numbers: a turn is a multiplication, a move is an addition.
    """
    own, true = race.driver.lane.track[0], race.board.dash[:, 0] + 1j * race.board.dash[:, 1]
    x, y, way = race.driver.lane.X[:3]
    _, true_x, true_y, true_way, _ = race.path[-1]
    turn = cmath.exp(1j * (true_way - way))                         # to begin with: the car is where it thinks it is
    shift = complex(true_x, true_y) - turn * complex(x, y)
    for _ in range(5):                                              # then the best place for all dashes together
        near = true[np.abs((turn * own + shift)[:, None] - true).argmin(1)]
        turn = complex(np.vdot(own - own.mean(), near - near.mean()))
        turn /= abs(turn)
        shift = complex(near.mean() - turn * own.mean())
    return turn, shift


def wrong_by(race: sim.Race, turn: complex, shift: complex) -> float:
    """Returns how far the place where the car thinks it is lies from its true place (cm). Infinite while it does not know."""
    lane = race.driver.lane
    if lane.ring is None:
        return math.inf
    _, x, y, _, _ = race.path[-1]
    return abs(turn * complex(lane.X[0], lane.X[1]) + shift - complex(x, y))


def wrong_lines(race: sim.Race, turn: complex, shift: complex) -> dict[str, list[float]]:
    """The car also remembers how far the solid lines are from the middle of the road. Returns how wrong that is at every cm of the lap, left and right (cm)."""
    lane, board = race.driver.lane, race.board
    dash, at_dash, lap = lane.track                                 # every dash: its place and how many cm along the lap; the length of the lap
    at = np.arange(0.0, lap)
    x, y = (np.interp(at, np.r_[0.0, at_dash], np.r_[q[-1], q]) for q in (dash.real, dash.imag))
    near = np.abs((turn * (x + 1j * y) + shift)[:, None] - (board.mid[:, 0] + 1j * board.mid[:, 1])).argmin(1)
    ink = view2.PLAIN["line"] / 2                                   # the car sees the middle of the ink, the board knows its inner edge
    left, right = lane.width(at, race_driver.HALF)
    return dict(left=np.abs(left - board.half_left[near] - ink).tolist(), right=np.abs(right - board.half_right[near] - ink).tolist())
