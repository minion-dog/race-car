"""Another car on the road (TC-RIV): race_car/rival.py, and what race_driver.py does with it. Our car stays behind it, or drives past it where there is room.

SIMULATION, and no picture either: the tests tell the driver where the other car is, as other.py would. On 28 Dec the real car stood behind a black box in its first lap (Race Car 20, two cars). No real second car was ever in front of it, and it has not passed anything yet.
The race on an empty road is in the other tests: there rival.py does nothing at all (TC-RIV-1).

Run only this file:  python -m unittest discover -s tests -p test_rival.py -v
"""

import math
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import helpers
import car_model
import lane
import race_driver
import sim
from moments import GAP_CM, knows, remembers

# =====================================================================
# CONSTANTS
# =====================================================================

LONG_CM, WIDE_CM = 7.0, 3.3         # a car (cm)
NOSE_CM = 5.4                       # so far before the place where our car is (the middle of the rear axle) its nose is (cm)
BOARD, BEGIN = "long", 20           # on this board of the simulator our car begins the race so many cm along the road
AHEAD_CM = 60.0                     # and the other car is so far in front of it, middle to middle (cm)
POINT_CM = 0.5                      # so far from each other are the points of a planned race
LOOK_S = 0.035                      # a picture, and a command, every so many seconds
SIGHT_CM = 60.0                     # further away the eyes find no car (cm)
NOW = 1000.0                        # the clock of the made-up drives (s)
SLOW_V, FAST_V = 20.0, 44.0         # so fast the other car drives (cm/s). Ours drives with 40 to 60 on this board
MIDDLE_V = 25.0                     # and in between (cm/s)
NO_CAR_CM, CALM_V = 12.0, 25.0        # what is no car seems to be so far in front of the nose (cm), and so fast our car drives on all the same (cm/s)
CREEP_V = 6.0                       # so slowly the other car of the real races of 28 Dec crept along (cm/s)
ROOM_CM = 2.0                       # so far inside the solid line the middle of our car stays beside a car that drives (cm)
PERSON_CM, CONE_CM = (1.6, 3.1), (1.6, 1.6)                         # a toy figure and a small cone: so long and so broad (cm)
BEFORE_CM = 5.0                     # at least so far before a person our car stands (cm)

# =====================================================================
# PUBLIC
# =====================================================================


class RivalTest(unittest.TestCase):
    """A race on a road that somebody else drives on (wish of the lecturer, outside of R1 to R7)."""

    def test_tc_riv_1_empty_road(self) -> None:
        """TC-RIV-1: nobody else is there. Then the plan of the race is not touched: the driver follows it itself, not a copy of it, and the word for the window stays empty."""
        drive = meets()
        self.assertTrue(drive.own_plan)
        self.assertEqual({""}, drive.words)

    def test_tc_riv_2_past_a_car_that_stands(self) -> None:
        """TC-RIV-2: a car stands on the straight, 3 cm beside the middle, once on the left side and once on the right. Our car drives past it on the other side, touches it nowhere, and its middle stays between the solid lines."""
        for side, word in ((-3.0, "PASS LEFT"), (3.0, "PASS RIGHT")):
            with self.subTest(f"{side:+.0f} cm"):
                drive = meets(side=side)
                self.assertGreater(drive.apart, 0.0, "it touched it")
                self.assertLess(drive.over, 0.0, "cm over the line")
                self.assertGreater(drive.past, LONG_CM, f"it did not come past it: {drive.words}")
                self.assertIn(word, drive.words)

    def test_tc_riv_3_stays_behind_a_fast_car(self) -> None:
        """TC-RIV-3: the car in front drives almost as fast as ours. Beside it our car would be for much too long, so it does not even try: it stays behind it, some cm away, and does not stop."""
        drive = meets(v=FAST_V, seconds=8.0)
        self.assertGreater(drive.apart, 3.0, "cm between them")
        self.assertLess(drive.over, 0.0, "cm over the line")
        self.assertLess(drive.past, 0.0)
        self.assertEqual({"", "CAR AHEAD"}, drive.words)
        self.assertGreater(drive.gone, 6.0 * FAST_V, "cm")

    def test_tc_riv_4_a_slow_car(self) -> None:
        """TC-RIV-4: a car drives in front of ours, three times slower, in the middle of the road. Our car stays behind it or passes it, but never touches it, and its middle stays between the lines."""
        drive = meets(v=SLOW_V, seconds=8.0)
        self.assertGreater(drive.apart, 0.0, "it touched it")
        self.assertLess(drive.over, 0.0, "cm over the line")
        self.assertGreater(drive.gone, 7.0 * SLOW_V, "cm: it waited although the other car drove on")

    def test_tc_riv_6_room_to_the_line(self) -> None:
        """TC-RIV-6: a car drives in front of ours, 2.5 cm beside the middle, with 20 or 25 cm/s. Our car drives past it and touches it nowhere, and its own middle stays at least 2 cm inside the solid line.

        On 28 Dec Race Car 20 was over the line in three of four passes, and Race Car 22 in its last one, in a bend (drive 133514): it planned only 0.8 cm of room.
        """
        for v in (SLOW_V, MIDDLE_V):
            for side in (-2.5, 2.5):
                with self.subTest(f"{v:.0f} cm/s, {side:+.1f} cm"):
                    drive = meets(side=side, v=v, seconds=8.0)
                    self.assertGreater(drive.apart, 0.0, "it touched it")
                    self.assertGreater(drive.past, LONG_CM, f"it did not come past it: {drive.words}")
                    self.assertLess(drive.over, -ROOM_CM)

    def test_tc_riv_5_in_the_first_lap(self) -> None:
        """TC-RIV-5: in the first lap there is no plan yet, so our car does not pass anybody. It gets slower behind a car that stands, and 14 cm behind it it stands, too."""
        speeds = [first_lap(gap)[-1] for gap in (60.0, 30.0, 20.0, 10.0)]
        self.assertEqual(sorted(speeds, reverse=True), speeds, "nearer, but not slower")
        self.assertGreater(speeds[0], 30.0)
        self.assertLess(speeds[-1], 2.0)

    def test_tc_riv_7_two_wrong_looks(self) -> None:
        """TC-RIV-7: in the first lap the eyes find something in two pictures only, 12 cm in front of our car, and then never again. Our car gets slower for it, but it does not stop, and a moment later it drives as if nothing had been there. What it sees in eight pictures stops it as before.

        On 28 Dec Race Car 23 stopped before its first turn for two such looks, and then it did not get round that turn (drive 142720). Only a bottle stood there, behind the board.
        """
        speeds, free = first_lap(NO_CAR_CM, looks=2, after=8), first_lap(NO_CAR_CM, looks=0, after=10)
        self.assertLess(speeds[1], free[1], "it did not get slower")
        self.assertGreater(min(speeds), CALM_V)
        self.assertEqual(free[-1], speeds[-1])
        self.assertLess(first_lap(NO_CAR_CM)[-1], 2.0)

    def test_tc_riv_8_it_drives_off_beside_us(self) -> None:
        """TC-RIV-8: a car stands at the side of the road, and in the moment when our car is beside it, it drives off, slower or faster than ours. The program goes on, our car touches it nowhere, and its middle stays between the solid lines.

        On the left side Race Car 22 and 23 ended with an error there (simulation, 28 Dec).
        """
        for side in (-5.5, 5.5):
            for v in (30.0, 70.0):
                with self.subTest(f"{side:+.1f} cm, {v:.0f} cm/s"):
                    drive = meets(side=side, v=v, seconds=4.0, waits=True)
                    self.assertGreater(drive.apart, 0.0, "it touched it")
                    self.assertLess(drive.over, 0.0, "cm over the line")

    def test_tc_riv_9_what_is_remembered(self) -> None:
        """TC-RIV-9: our car drives past a car that stands: it remembers the place for the next lap, because behind a bend it would see it too late. It drives past a car that creeps along with 6 cm/s: a lap later that one is somewhere else, so there is nothing to remember.

        In five real races with a second car (28 Dec) our car braked 15 times for a remembered place, and 13 times nobody was there.
        """
        for v, places in ((0.0, 1), (CREEP_V, 0)):
            for side in (-3.0, 3.0):
                with self.subTest(f"{side:+.1f} cm, {v:.0f} cm/s"):
                    drive = meets(side=side, v=v, seconds=6.0)
                    self.assertGreater(drive.past, LONG_CM, "our car did not get past it")
                    self.assertEqual(drive.stood, places, "remembered places")


    def test_tc_riv_10_the_gear_goes_on(self) -> None:
        """TC-RIV-10: another car was here a moment ago and is gone. Our car drives only so fast that it could stop for it, but the lap counts for the automatic gear all the same. Right behind another car it does not count.

        Until Race Car 25 no lap counted for 30 s after another car had been seen: in three real races of 28 Dec (19:26 to 19:28) our car stayed in gear 4 up to the end.
        """
        for there in (False, True):
            with self.subTest("another car is there" if there else "it is gone"):
                driver, board, plan, car = ready()
                driver.rival.t_met, driver.rival.way_met = NOW, driver.lane.way
                driver.things = seen(car, on_the_board(board, BEGIN + AHEAD_CM / 2, 0.0)) if there else []
                with mock.patch.object(driver, "known_road"):       # where our car is it knows
                    for k in range(5):
                        driver.think(NOW + k * LOOK_S, [], None, None, 0.1)
                self.assertIsNot(plan, driver.note[2], "it drives as if there had been nobody")
                self.assertEqual(not there, driver.leg is not None)

    def test_tc_riv_11_two_laps_alone(self) -> None:
        """TC-RIV-11: since our car has seen another one it has driven two whole laps without meeting anybody. Then nothing stands on this road, and it follows the plan of the race itself again, at full speed. Until then it drives slower."""
        for laps, slower in ((0.5, True), (1.9, True), (2.1, False)):
            with self.subTest(laps=laps):
                driver, _, plan, _ = ready()
                driver.rival.t_met, driver.rival.way_met = NOW, driver.lane.way - laps * driver.lane.ring
                driver.race(NOW, NOW)
                self.assertEqual(slower, driver.note[2] is not plan)

    def test_tc_riv_12_full_stop_for_a_person(self) -> None:
        """TC-RIV-12: a person stands on the road, in the middle or so far beside it that our car would find room to pass. It makes a full stop before them and stands as long as they are there. When they are gone it drives on."""
        for side in (0.0, 3.0, -3.0):
            with self.subTest(f"{side:+.0f} cm"):
                drive = meets(side=side, seconds=4.0, kind="human", size=PERSON_CM)
                self.assertGreater(drive.apart, BEFORE_CM, "cm between the two")
                self.assertLess(drive.v, 1.0, "cm/s at the end")
                self.assertGreater(meets(side=side, seconds=6.0, taken=4.0, kind="human", size=PERSON_CM).v, SLOW_V)

    def test_tc_riv_13_past_a_cone(self) -> None:
        """TC-RIV-13: a small cone stands on the road, in the middle or beside it. Our car drives past it without a stop, touches it nowhere, and its middle stays between the solid lines."""
        for side in (0.0, 3.0, -3.0):
            with self.subTest(f"{side:+.0f} cm"):
                drive = meets(side=side, seconds=4.0, kind="object", size=CONE_CM)
                self.assertGreater(drive.apart, 0.0, "it touched it")
                self.assertLess(drive.over, 0.0, "cm over the line")
                self.assertGreater(drive.past, LONG_CM, "our car did not get past it")
                self.assertGreater(drive.least, CREEP_V, "cm/s where it was slowest")


# =====================================================================
# HELPERS
# =====================================================================


def rectangle(x: float, y: float, way: float, size: tuple[float, float] = (LONG_CM, WIDE_CM)) -> np.ndarray:
    """The four corners of a car whose middle is there (cm), one after the other. size: of something else that is so long and so broad."""
    c, s, a, b = math.cos(way), math.sin(way), size[0] / 2, size[1] / 2
    return np.array([(x + c * p - s * q, y + s * p + c * q) for p, q in ((a, b), (a, -b), (-a, -b), (-a, b))])


def on_the_board(board: sim.Board, along: float, side: float, size: tuple[float, float] = (LONG_CM, WIDE_CM)) -> np.ndarray:
    """The four corners of a car (or of something of this size) that stands so far along the road and so far to the left of its middle (cm)."""
    k = int(along % board.lap / board.step) % board.n
    return rectangle(*(board.mid[k] + side * board.normal[k]), float(board.way[k]), size)


def between(one: np.ndarray, two: np.ndarray) -> float:
    """How far two such rectangles are from each other (cm), 0 = they touch."""
    if all((one @ n).max() >= (two @ n).min() and (two @ n).max() >= (one @ n).min() for P in (one, two) for n in (P[1] - P[0], P[2] - P[1])):
        return 0.0
    least = math.inf
    for P, Q in ((one, two), (two, one)):
        for a, b in zip(Q, np.roll(Q, -1, 0)):
            part = np.clip((P - a) @ (b - a) / ((b - a) @ (b - a)), 0.0, 1.0)
            least = min(least, float(np.hypot(*(P - a - part[:, None] * (b - a)).T).min()))
    return least


def nearest(board: sim.Board, point: np.ndarray) -> int:
    """The place of the road that is nearest to this point."""
    return int(np.hypot(*(board.mid - point).T).argmin())


def beside(board: sim.Board, point: np.ndarray) -> float:
    """How far to the left of the middle of the road this point is (cm)."""
    j = nearest(board, point)
    return float((point - board.mid[j]) @ board.normal[j])


def seen(car: dict, other: np.ndarray, kind: str = "car") -> list[dict]:
    """What other.py says about this rectangle when our car stands there: a list with one thing, or nothing when it is not in the picture. kind: "object" = a small thing, "human" = a person."""
    c, s = math.cos(car["th"]), math.sin(car["th"])
    a, b = other[:, 0] - car["x"], other[:, 1] - car["y"]
    x, y = a * c + b * s, b * c - a * s
    if x.min() < lane.AHEAD + 1.0 or x.min() > SIGHT_CM:
        return []
    column, row = lane.picture(x - lane.AHEAD, y)
    if column.max() < 0 or column.min() > 639:
        return []
    return [dict(ahead=float(x.min()), left=float(y.max()), right=float(y.min()), sure=0.9, box=(max(float(column.min()), 0.0), 120.0, min(float(column.max()), 639.0), min(float(row.max()), 359.0)), **({} if kind == "car" else dict(kind=kind)))]


def ready() -> tuple[race_driver.RaceDriver, sim.Board, dict, dict]:
    """Returns a driver in the race on BOARD, BEGIN cm along the road, the board, the plan of the race, and the car as the simulator sees it."""
    driver, board = knows(BOARD)
    for _ in driver.best_way(4, driver.g):
        pass
    plan = driver.plans[4]
    x, y, way = (float(plan[q][int(BEGIN / POINT_CM)]) for q in ("x", "y", "th"))
    car = car_model.new(x, y, way, v=30.0)
    driver.running, driver.track, driver.steer, driver.k_now, driver.k_way = True, plan, helpers.STOP, 0.0, 0.0
    driver.place, driver.lane.quality, driver.rolls, driver.cm = SimpleNamespace(lost=False, sure=1.0), 1.0, 1.0, 100.0
    driver.cm_sure, driver.lane.since, driver.lane.at, driver.lane.off = 100.0, 1000.0, float(BEGIN), 0.0
    driver.lane.X[:], driver.lane.car.t, driver.lane.t_near = (x, y, way, 30.0, 0.0, 1.0, 1.0, 0.0), NOW, NOW
    driver.lane.command(0.0, helpers.STOP, helpers.STOP)
    return driver, board, plan, car


def meets(side: float | None = None, v: float = 0.0, seconds: float = 5.0, taken: float = math.inf, waits: bool = False, kind: str = "car", size: tuple[float, float] = (LONG_CM, WIDE_CM)) -> SimpleNamespace:
    """The race on BOARD. Another car stands or drives (v cm/s) AHEAD_CM in front of ours, so many cm to the left of the middle of the road. Neither side nor v: the road is empty.
    taken: after so many seconds a hand takes the other car away. waits: it stands until our nose is beside it, and only then it drives. kind and size: it is no car (see seen()), but so long and so broad (cm).

    Returns: apart (least room between the two, cm), over (so far the middle of our car came over a line, less than 0 = it stayed inside), past (at the end our middle is so far in front of the other one, cm),
    gone (cm that our car drove), v (its speed at the end), least (its lowest speed), stood (so many places are remembered for the next lap), words (for the window), own_plan (it always followed the plan of the race itself)."""
    driver, board, plan, car = ready()
    there, t, along = side is not None or v > 0, NOW, BEGIN + AHEAD_CM
    out = SimpleNamespace(apart=math.inf, over=-math.inf, past=0.0, gone=0.0, v=0.0, least=math.inf, words=set(), own_plan=True)
    while t < NOW + seconds:
        there = there and t < NOW + taken
        place = car["x"], car["y"], car["th"], car["v"], car["k"], 1.0, 1.0, 0.0
        step = (driver.on(plan, *place[:3])[0] - driver.lane.at + plan["ring"] / 2) % plan["ring"] - plan["ring"] / 2
        driver.lane.at, driver.lane.off, out.gone = (driver.lane.at + step) % plan["ring"], beside(board, np.array(place[:2])), out.gone + step
        other = on_the_board(board, along, side or 0.0, size)
        driver.lane.X[:], driver.lane.car.t, driver.lane.t_near, driver.things = place, t, t, seen(car, other, kind) if there else []
        driver.race(t, t)
        driver.rescue(t)
        steer, gas, _ = driver.act(t)
        out.words.add(driver.rival.word)
        out.own_plan = out.own_plan and driver.note[2] is plan
        for _ in range(round(LOOK_S / sim.STEP)):
            car = car_model.step(car, steer, gas, sim.STEP)
        waits = waits and out.gone + BEGIN + NOSE_CM < along - LONG_CM / 2 + 1.0
        t, driver.cm, along = t + LOOK_S, driver.cm + LOOK_S * car["v"], along + LOOK_S * (0.0 if waits else v)
        out.least = min(out.least, car["v"])
        ours = np.array([car["x"] + sim.MIDDLE * math.cos(car["th"]), car["y"] + sim.MIDDLE * math.sin(car["th"])])
        if there:
            out.apart = min(out.apart, between(rectangle(*ours, car["th"]), other))
        left, j = beside(board, ours), nearest(board, ours)
        out.over = max(out.over, left - float(board.half_left[j]), -left - float(board.half_right[j]))
    out.v, out.past, out.stood = car["v"], out.gone + BEGIN - along, len(driver.rival.stood)
    return out


def first_lap(gap: float, side: float = 0.0, looks: int = 8, after: int = 0) -> list[float]:
    """In the first lap a car stands on the straight road, so many cm in front of the nose of ours and `side` cm to the left of its middle. It is seen in so many pictures (looks), and then in so many it is not (after).
    Returns the speed that our car wants at every picture (cm/s)."""
    driver, at, t = race_driver.RaceDriver(auto=True), np.arange(1.0, 100.0, GAP_CM), NOW
    remembers(driver.lane, np.stack([at, np.zeros(len(at))], 1), at, 10.0)
    driver.running = True
    driver.lane.X[:5] = 10.0, 0.0, 0.0, 30.0, 0.0
    speeds = []
    for k in range(looks + after):                                  # our car does not come nearer in this time
        t = NOW + k * LOOK_S
        driver.lane.car.t, driver.road = t, None
        driver.lane.where()
        driver.things = seen(dict(x=10.0, y=0.0, th=0.0), rectangle(10.0 + 5.4 + gap + LONG_CM / 2, side, 0.0)) if k < looks else []
        driver.follow(t, t)
        speeds.append(float(driver.note[3]))
    return speeds


if __name__ == "__main__":
    unittest.main()
