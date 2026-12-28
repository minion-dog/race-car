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
HELD_V, HELD_DROP = 8.0, 4.0        # held_before_bends: something holds the car at this speed, where the plan gets slower by so much (cm/s)
HELD_AHEAD_S = 0.25                 # within so many seconds
CAUGHT_UP, HELD_MOST_S = 0.75, 3.0  # it has caught up when it drives this share of the planned speed. After so long nobody waits any more (s)
STANDS = 1.0                        # slower than this the car stands (cm/s)
LOOK_MOST_S = 6.0                   # so long first_look waits for the road (s)
LOCKED = 0x00, 0xFF                 # the wheels as far to the left and to the right as they go
FITS_CM, SWING_CM = 1.5, 40.0       # a turn fits when the middle of the car stays so far inside the outer line on so many cm. 1 cm: since Race Car 17 it stops on purpose when it would come nearer. 0.5 cm: it cannot know its road better
WHEELS_CM = 1.65                    # half as wide is the car: with its middle nearer to a line than this its wheels are over it (cm, measured on the real car)
HAND_S = 2.0                        # lifted_after_w: so long the car is in the hand, and so long it stands after that before G (s)
HANGS_AT = 0x30                     # hang_in_a_turn: the standing car does not start while its wheels are turned further than this (bytes from straight; the stops are 0x80 away)
FREE_CM = 3.0                       # it is free again when it has driven so far (cm)
FLAT_V = 40.0                       # planned_speeds: the plan is this speed everywhere (cm/s)
UNSURE = 0.3                        # and so sure the driver is of its place, from 0 to 1. In good drives it is 0.9 and more
AWAY_CM, ROOMS_CM = 4.0, (2.0, 8.0)    # its planned way lies so far beside the car, and it has so much room to the nearer line: little, and much (cm)
TOUCHED_S = 1.0                     # two_keys: so long it has stood when somebody pushes it (s). In the first 10 pictures after it stopped the program still learns how its place looks
STRAIGHT_CM = 20.0                  # two_keys: the direction of the road is looked at on so many cm before the car

# =====================================================================
# IN OTHER PROCESSES
# =====================================================================


class Drive:
    """One simulated drive in another process."""

    def __init__(self, job, arguments: tuple, more: dict) -> None:
        """Begins the drive at once, or with ON_DEMAND when its result is wanted for the first time."""
        self.begin = lambda: workers().submit(job, *arguments, **more)
        self.future: Future | None = None if ON_DEMAND else self.begin()

    def start(self) -> None:
        """Begins the drive, if it has not begun yet."""
        self.future = self.future or self.begin()

    def result(self):
        """Waits for the end of the drive and returns what it returned. A mistake in the program during the drive is raised here again."""
        self.start()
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


def whole_run(seed: int, shape: str, race_s: float = 0.0, *, straight: float | None = None, slow: bool | None = None, turns: tuple[float, float] | None = None,
              watch: bool = False, **more) -> dict:
    """The warm-up lap, and then so many seconds of the race. Returns everything that the tests want to know about it.

    straight: the car is put down where the road is straight for only so many cm. slow: True or False = the car that answers to the steering slowest or quickest.
    turns: how strongly the car turns to the left and to the right, against the usual car (1 = the same).
    watch: also write down which files are opened. more: see new_race.
    """
    race = new_race(seed, shape, **more)
    if slow is not None:
        race.habits.update({name: sim.HABITS[name][slow] for name in ("dead", "wheels")})
    if turns is not None:
        race.steer_left, race.steer_right = turns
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
    """Returns the moments (s) when the car began to roll back without a good reason. There are three: its middle was over a solid line within the last second;
    or it still learned the road, its wheels were at the stop, and the turn did not fit all the same (see does_not_fit);
    or it is on the road that it has learned (it still looks for its place there: FIND), and in this turn its wheels would come over the line even with the steering at the stop."""
    begins = [(b[0], a[1], a[3]) for a, b in zip(race.commands, race.commands[1:]) if b[3] == "BACK" and a[3] != "BACK"]
    return [t for t, steer, word in begins if max((beyond(race.board, q) for q in race.path if t - 1.0 < q[0] <= t), default=-9.0) < 0
            and not (word == "LEARN" and steer in LOCKED and does_not_fit(race, t, steer, FITS_CM))
            and not (word in ("RACE", "READY", "FIND") and does_not_fit(race, t, LOCKED[steer > helpers.STOP], WHEELS_CM))]


def does_not_fit(race: sim.Race, t: float, steer: int, room: float) -> bool:
    """The car goes on from its true place at time t with the wheels at the stop. Does its middle come over the outer line of the bend, or nearer to it than `room` (cm), before the car has come round?"""
    _, x, y, way, v = [q for q in race.path if q[0] <= t][-1]
    turn, half = (1, race.board.half_right) if steer == LOCKED[0] else (-1, race.board.half_left)               # to the left the right line is the outer one
    bend = race.tightest(steer, v)
    for _ in range(int(SWING_CM / 0.5)):
        way += 0.5 * bend
        x, y = x + 0.5 * math.cos(way), y + 0.5 * math.sin(way)
        middle = np.array([x + sim.MIDDLE * math.cos(way), y + sim.MIDDLE * math.sin(way)])
        i = int(np.hypot(*(race.board.mid - middle).T).argmin())
        side, angle = turn * float((middle - race.board.mid[i]) @ race.board.normal[i]), turn * (way - float(race.board.way[i]))
        if -side - float(half[i]) > -room:
            return True
        if side > 0 and math.sin(angle) > 0.15:                     # it looks to the inside of the bend and is there: it has come round
            return False
    return False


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
    """In the race something hits the car: it lies beside the road and looks away from it. side: 1 = to the left, -1 = to the right. Returns how it goes on.

    beside: the longest way that it drove forwards in one go with its middle over a solid line (cm).
    """
    race = new_race(seed, shape)
    race.start()
    race.run(WARM_S, word="RACE")
    out = dict(raced=race.command[2] == "RACE", before=race.story())
    if out["raced"]:
        race.run(2.0)
        race.referee = False
        race.throw(side * THROWN_CM, side * THROWN)
        hit, most, on_again, beside, gone = race.t, -9.0, None, 0.0, 0.0
        while race.t < hit + 12.0:
            race.run(0.05)
            gone = gone + 0.05 * race.car["v"] if race.out and race.car["v"] > 0 else 0.0
            beside = max(beside, gone)
            most = max(most, race.beyond) if on_again is None else most
            if on_again is None and most > 0 and not race.out and race.command[2] == "RACE":
                on_again = race.t - hit
        out.update(most=most, on_again=on_again, beside=beside, words=[q[3] for q in race.commands if q[0] > hit], beyond=race.beyond, story=race.story())
    return out


def held_before_bends(seed: int, shape: str, seconds: float) -> dict:
    """In the race something holds the car for a moment wherever its plan gets slower: it drives only HELD_V cm/s then, less than everything that is planned there.

    That is what the film of drive 200600 (26 Dec) shows before a bend. Returns for every time how many seconds it took until the car was almost as fast as planned.
    """
    race = new_race(seed, shape, rough=True)
    race.start()
    race.run(WARM_S, word="RACE")
    out = dict(raced=race.command[2] == "RACE", before=race.story(), slow_s=[])
    if out["raced"]:
        race.run(1.0)
        driver, until, held = race.driver, race.t + seconds, None
        while race.t < until and race.end is None:
            race.run(0.02)
            now = planned(driver)
            if held is None and race.command[2] == "RACE" and now - planned(driver, HELD_AHEAD_S) > HELD_DROP and race.car["v"] > 0.7 * now:
                race.car["v"], held = HELD_V, race.t
            elif held is not None and (race.car["v"] > CAUGHT_UP * now or race.t - held > HELD_MOST_S):
                out["slow_s"].append(race.t - held)
                held = None
                race.run(PIECE_S)
    return dict(out, story=race.story())


def camera_pause(seed: int, shape: str, seconds: float) -> dict:
    """In the race no picture comes for so many seconds, then they come again. Returns how the car stops, and how it goes on with nobody helping it."""
    race = new_race(seed, shape, rough=True)
    race.start()
    race.run(WARM_S, word="RACE")
    out = dict(raced=race.command[2] == "RACE", before=race.story())
    if out["raced"]:
        where = place_of(race)
        race.run(2.0)
        race.view, begin, at, stood = "none", race.t, race.driven, None
        out["speed"] = race.car["v"]
        while race.t < begin + seconds:
            race.run(0.02)
            stood = race.t - begin if stood is None and abs(race.car["v"]) < STANDS else stood
        out.update(stood=stood, far=race.driven - at, last_picture=race.t_looked, late=[gas for t, _, gas, _ in race.commands if t > race.t_looked + helpers.OLD_S])
        race.view, again, at = "road", race.t, race.driven
        race.run(6.0)
        out.update(after=race.driven - at, words=[q[3] for q in race.commands if q[0] > again], wrong=wrong_by(race, *where), end=race.end,
                   outs=[q for q in race.outs if q[0] > begin], story=race.story())
    return out


def first_look(seed: int, shape: str, sight: float, stand: float, misled: bool = False, **more) -> dict:
    """The camera looks up by `sight` radians and not by the usual angle. The car stands so many seconds, then G. Returns when it saw the road for the first time (s after G), and if it drives then.

    misled: while it stood it took bright for dark and dark for bright. more: see new_race.
    """
    race = new_race(seed, shape, sight=sight, **more)
    race.driver.flip = misled
    race.start(stand)
    begin, saw = race.t, None
    while saw is None and race.t < begin + LOOK_MOST_S and race.end is None:
        race.run(0.05)
        saw = race.t - begin if race.driver.n_see else None
    tilt = lane.LENS[4]
    race.run(2.0)
    return dict(saw=saw, tilt=tilt, far=race.driven, story=race.story())


def planned_speeds(seed: int, shape: str, seconds: float) -> dict:
    """In the race the plan is made flat, FLAT_V everywhere. So it shows at once when the driver wants less than its plan: first it is not sure of its place, then its planned way lies AWAY_CM beside it,
    later no picture comes for so many seconds.

    Returns the speeds that it wanted: when all was well, while it was unsure, beside its way with so much room to the nearer line, and (how old the newest picture was, speed, throttle) while no picture came.
    """
    race = new_race(seed, shape)
    race.start()
    race.run(WARM_S, word="RACE")
    out = dict(raced=race.command[2] == "RACE", before=race.story())
    if out["raced"]:
        driver, place = race.driver, race.driver.place
        race.run(1.0)
        driver.track["v"][:] = FLAT_V
        race.run(0.2)
        out["sure"], look = driver.goal, place.see

        def see(*picture) -> None:
            """The same look at the picture, but it is not sure afterwards."""
            look(*picture)
            place.sure = UNSURE
        place.see = see
        race.run(0.2)
        out["unsure"], place.see = driver.goal, look
        race.run(0.2)
        track, out["beside"] = driver.track, {}
        side, wide = track["side"], track["wide"]
        for room in ROOMS_CM:
            track["side"], track["wide"] = side + AWAY_CM, np.stack([np.abs(side) + room] * 2)
            race.run(0.2)
            out["beside"][room] = driver.goal
        track["side"], track["wide"] = side, wide
        race.run(0.2)
        race.view, out["old"] = "none", []
        race.run(0.05)                                              # the pictures that are on their way still come
        until = race.t_looked + seconds
        while race.t < until:
            race.run(sim.STEP)
            out["old"].append((race.t - race.t_looked, driver.goal, race.command[1]))
    return dict(out, story=race.story())


def hang_in_a_turn(seed: int, shape: str) -> dict:
    """In the race, as soon as the wheels are at the stop, something stops the car, and it does not start again before they come back (HANGS_AT). So it was six times on the thick outer line of a U-turn on 26 and 27 Dec.

    Returns when it hung, how many seconds later it was free again, and how the race went on.
    """
    race = new_race(seed, shape)
    race.start()
    race.run(WARM_S, word="RACE")
    out = dict(raced=race.command[2] == "RACE", before=race.story(), hung=None, free=None)
    if out["raced"]:
        until = race.t + RACE_S
        while race.t < until and race.end is None and (race.command[0] not in LOCKED or race.command[2] != "RACE"):
            race.run(0.02)
        if race.command[0] in LOCKED and race.end is None:
            race.stuck, race.car["v"], out["hung"], at = HANGS_AT, 0.0, race.t, race.driven
            while race.driven - at < FREE_CM and race.t < out["hung"] + 6.0 and race.end is None:
                race.run(0.02)
            if race.driven - at >= FREE_CM:
                race.stuck, out["free"] = None, race.t - out["hung"]
                race.run(5.0)
    return dict(out, end=race.end, story=race.story())


def camera_touched(seed: int, shape: str, sight: float, usual: float) -> dict:
    """The car stands on the road and its camera looks up by `sight` radians. Then somebody carries the car somewhere else on the board and touches the camera: now it looks up
    by the usual angle. Returns which tilt the driver believed in before, which one a second after that, and when it saw the road after G."""
    race = new_race(seed, shape, sight=sight)
    race.start(1.0)
    race.driver.stop()
    out = dict(before=lane.LENS[4])
    race.eye["lens"] = (*race.eye["lens"][:4], usual, *race.eye["lens"][5:])
    race.lay(race.board)
    race.put(race.place + race.board.n // 3)
    race.start(1.0)
    out["after"], begin = lane.LENS[4], race.t
    while not race.driver.n_see and race.t < begin + LOOK_MOST_S:
        race.run(0.05)
    return dict(out, saw=race.t - begin, story=race.story())


def lifted_after_w(seed: int, shape: str, sight: float, held: float) -> dict:
    """The key W. The camera looks up by `sight` radians. At MAP READY a hand lifts the car for HAND_S seconds, and there the camera looks up by `held` radians. Then the hand puts it back at the same place.

    Returns which tilt the driver had measured in the warm-up lap, and in which one it believes when G could come.
    """
    race = new_race(seed, shape, sight=sight)
    race.start(learn=True)
    race.run(WARM_S, word="MAP READY")
    out = dict(ready=race.command[2] == "MAP READY", before=race.story())
    if out["ready"]:
        race.driver.stop()
        out["measured"] = lane.LENS[4]
        for up in (held, sight):
            race.eye["lens"] = (*race.eye["lens"][:4], up, *race.eye["lens"][5:])
            race.lay(race.board)
            race.stand(HAND_S)
        out["at_g"] = lane.LENS[4]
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
        own.tilted(lane.LENS[4] + higher, lane.LENS[5], longer)     # since Race Car 8 it takes the whole tilt and the roll, not the difference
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

    How the camera sits belongs to the car and not to the road. Since Race Car 8 the key N and the start of the program both go half of the way back to the usual place
    (RaceDriver.forget). So both drivers get what the first one believed BEFORE the key N. Until 26 Dec this test took it after N: then only the new driver went back twice.
    """
    first = new_race(first_seed, first_shape)
    first.start()
    first.run(8.0)
    first.driver.stop()
    sits, commands = list(lane.LENS), []
    for used in (True, False):
        lane.LENS[:] = sits
        if used:
            first.driver.forget()                                   # the key N
        race = sim.Race(sim.Board(seed, shape), first.driver if used else sim.new_driver(), seed)
        race.clock += 100.0                                         # for both the same, and later than the first drive: a clock never goes back
        race.start()
        race.run(4.0)
        commands.append(race.commands)
    return commands[0], commands[1]


# =====================================================================
# DRIVES FOR TC-KEY AND TC-CNT: W, then G, and the laps that the program counts
# =====================================================================


def two_keys(seed: int, shape: str, seconds: float, carried: float = 0.0, pushed: tuple[float, float] | None = None, covered: float | None = None) -> dict:
    """The key W: the warm-up lap. At MAP READY the program is stopped, as race_car.py does it. A hand may put the car down somewhere else, so big a share of the lap further on. A second later the key G.

    pushed: a second later somebody touches the car: it stands so many cm further on along the road and is turned by so much (radians, + = to the left).
    covered: something covers the road in the pictures while the car waits, and for so many seconds after G. Before G it is gone for a second when that is 0.

    Returns how it stood after W, if it still believes to stand there when G comes, the words after G with their times (s after G), the laps that it counted since G and really drove, and if its place is
    still on trial at the end.
    """
    race = new_race(seed, shape)
    race.start(learn=True)
    race.run(WARM_S, word="MAP READY")
    out = dict(ready=race.command[2] == "MAP READY", before=race.story(), warm_up=race.t)
    if not out["ready"]:
        return out
    driver, board = race.driver, race.board
    driver.stop()
    ahead = board.way[(race.place + int(STRAIGHT_CM / board.step)) % board.n]
    out.update(speed=race.car["v"], beyond=race.beyond, dashes=len(driver.marks), bend=abs(float(np.angle(np.exp(1j * (ahead - board.way[race.place]))))), knows_place=driver.info["parked"])
    if carried:
        race.put(race.place + int(carried * board.n))
    if pushed:
        race.stand(TOUCHED_S)
        race.put(race.place + round(pushed[0] / board.step), race.side, float(race.car["th"] - board.way[race.place]) + pushed[1])
    if covered is not None:
        race.view = "floor"
        race.stand(1.0)
        race.view = "floor" if covered else "road"
    begin, laps = race.t, race.laps
    race.stand(1.0)
    out["stays"] = driver.info["parked"]
    driver.start()
    out["laps_at_g"] = float(driver.laps)
    race.run(covered or 0.0)
    race.view = "road"
    race.run(seconds)
    out.update(words=[(t - begin, word) for t, _, _, word in race.commands if t >= begin], counted=float(driver.laps), laps=race.laps - laps, on_trial=driver.trial is not None,
               end=race.end, story=race.story())
    driver.stop()
    driver.start(learn=True)                                        # W once more: it learns the road anew
    return dict(out, forgets=driver.lane.track is None)


def first_lap(seed: int, shape: str, older: bool = False) -> dict:
    """The key G on a new road, until the race begins. older: with the speeds that its gear has for the warm-up lap, as until Race Car 12.

    Returns after how many seconds it raced, and how the lap went.
    """
    race = new_race(seed, shape)
    if older:
        race.driver.other["learn"] = race.driver.g["learn"]
    race.start()
    race.run(WARM_S, word="RACE")
    return dict(raced=race.command[2] == "RACE", seconds=race.t, story=race.story())


def lose_place(seed: int, shape: str, seconds: float, unsure: float = 0.0) -> dict:
    """In the race nothing in the pictures seems to fit any more, as after the hole in the WiFi in drive 000547. The program gives its place up, looks for it while it drives on, and races again.
    For the first `unsure` seconds it cannot be sure of any place, as on a road with pieces that look alike.

    Returns the way that it drove without knowing its place (laps), how far the first place that it believed after that was from the true one (cm), and the laps since the race began: those that
    it counted, and those that it really drove. learned: so often it learned the road anew in the race.
    """
    race = new_race(seed, shape)
    race.start()
    race.run(WARM_S, word="RACE")
    out = dict(raced=race.command[2] == "RACE", before=race.story())
    if out["raced"]:
        driver, place, where = race.driver, race.driver.place, place_of(race)
        counted, laps, look, proven, roads = driver.laps, race.laps, place.see, driver.proven, driver.roads
        race.run(3.0)
        begin, lost, wrong, before = race.t, 0.0, None, race.laps

        def see(*picture) -> None:
            """The same look at the picture, but nothing fits. Once the program has given this place up it looks for a new one, and that sees normally."""
            look(*picture)
            place.lost = True

        def in_doubt(guess) -> bool | None:
            """Is this found place the right one? None = not known yet."""
            right = proven(guess)
            return None if right and race.t < begin + unsure else right
        place.see, driver.proven = see, in_doubt
        while race.t < begin + seconds and race.end is None:
            race.run(0.05)
            lost, before = lost + (race.laps - before) * (driver.place is None), race.laps
            if wrong is None and driver.place not in (None, place):
                wrong = wrong_by(race, *where)
        out.update(lost=lost, wrong=wrong, counted=driver.laps - counted, laps=race.laps - laps, end=race.end, learned=driver.roads - roads)
    return dict(out, story=race.story())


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


def planned(driver, later: float = 0.0) -> float:
    """Returns the speed that the driver wants on its path where the car is now, or where it will be so many seconds later (cm/s)."""
    track, X = driver.track, driver.lane.X
    cm = driver.on(track, *X[:3])[0] * track["scale"] + later * X[3]
    return float(track["v"][int(cm / race_driver.STEP) % len(track["v"])])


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
