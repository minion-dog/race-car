"""The fastest path round the road (TC-LIN): line.py, and the steering that keeps the car on it. Unit tests, no camera, no window.

In a drive line.py gets the road as the car has learned it. Here it gets the true road of a made-up board. Bends, distances and lap times are
worked out again in this file, from the points of the path only: so a mistake in line.py cannot hide itself.

Run only this file:  python -m unittest discover -s tests -p test_line.py -v
"""

import functools
import math
import unittest

import numpy as np

import helpers  # sets the paths for the next five
import car_model
import lane
import line
import race_driver
import sim

# =====================================================================
# CONSTANTS
# =====================================================================

BOARDS = {"oval": (5501, "oval", False), "bean, against the clock": (5502, "bean", True), "S": (5503, "S", False), "L": (5504, "L", False)}
SLOW, TOP = race_driver.GEARS[2]["race"]                            # gear 3: speed in the tightest bend and on a straight (cm/s)
GRIP = 0.07 * SLOW ** 2             # speed x speed x bend may never be more than this (cm/s2), as in race_driver.py
NO_LIMIT = 1e9                      # tyres that hold at any speed
LEFT, RIGHT = 1 / 16.2, 1 / 11.2    # the tightest bends of the real car (1/cm): measured, a radius of 16.2 cm to the left and 11.2 cm to the right
POWER = sum(sim.POWER) / 2          # battery and floor of an average drive
RUB = sum(car_model.ROUGH["rub"]) / 2                               # so much of what the table car_model.KEEP says a bend really costs the car: the middle of six real races
MOST_RUB = max(car_model.ROUGH["rub"])                              # and the most in one of them
HALF_CAR = 1.65                     # half the width of the car (cm)
OFTEN_CM = 2.0                      # the real car comes nearer to a line than its path wants, in 90 % of the pictures by no more than this (16 real races of 27 Dec, cm)
AXLE_TO_MIDDLE = 1.9                # the path is the one of the rear axle, the middle of the car is so far ahead of it (cm)
CLOSE = 1.05                        # 5 % for the difference between a smooth path and one with a point every 2 cm
BACK_CM = 40.0                      # after so many cm a car that was beside the path must be back on it, about six car lengths
ON_PATH_CM = 0.5                    # on it = not further away than this

# =====================================================================
# PUBLIC
# =====================================================================


class LineTest(unittest.TestCase):
    """The path with the lowest lap time, not the shortest one, on four boards (R6)."""

    def test_tc_lin_1_between_the_lines(self) -> None:
        """TC-LIN-1: on the path the whole width of the car stays between the solid lines, all along the lap."""
        for name in BOARDS:
            with self.subTest(name):
                self.assertGreater(least_room(name), HALF_CAR)

    def test_tc_lin_8_room_for_a_slip(self) -> None:
        """TC-LIN-8: between the side of the car and the solid lines there is so much room on the path that a slip does not matter: more than the real car leaves its path by, in 90 % of the pictures.

        Until Race Car 16 it was 1.7 cm. In 16 real races of 27 Dec the car came over a line with one side 69 times. In 34 of them small slips had added up.
        """
        for name in BOARDS:
            with self.subTest(name):
                self.assertGreater(least_room(name), HALF_CAR + OFTEN_CM)

    def test_tc_lin_2_never_too_tight(self) -> None:
        """TC-LIN-2: no bend of the path is tighter than the car can turn, to the left and to the right."""
        for name in BOARDS:
            with self.subTest(name):
                _, bend = steps_and_bends(path(name))
                self.assertLess(bend.max(), LEFT)
                self.assertLess(-bend.min(), RIGHT)

    def test_tc_lin_3_faster_beats_shorter(self) -> None:
        """TC-LIN-3: the path is longer than the shortest one that this car can drive, and a lap on it takes less time all the same."""
        for name in BOARDS:
            with self.subTest(name):
                fastest, shortest = path(name), path(name, shortest=True)
                self.assertGreater(steps_and_bends(fastest)[0].sum(), steps_and_bends(shortest)[0].sum())
                self.assertLess(lap_time(fastest), lap_time(shortest))

    def test_tc_lin_4_faster_than_the_dashes(self) -> None:
        """TC-LIN-4: a lap on the path takes less time than a lap along the dashes, and it takes as long as line.py says."""
        for name in BOARDS:
            with self.subTest(name):
                self.assertLess(lap_time(path(name)), lap_time(middle(name)))
                self.assertAlmostEqual(1.0, lap_time(path(name)) / path(name).time, delta=0.02)

    def test_tc_lin_5_speeds_of_this_car(self) -> None:
        """TC-LIN-5: the planned speeds are possible: getting slower gently, getting faster not more than the car can, no bend too fast for the tyres.

        Until 26 Dec a bend cost the car of this test as much as the table says. The races of 25 and 26 Dec show 0.1 to 0.5 of that, and since Race Car 8 the program begins with
        0.3 and not with 1: the test then called speeds impossible that the real car drives. Now the plan must be possible for the weakest car of these races.
        """
        for name in BOARDS:
            with self.subTest(name):
                v = path(name).v
                step, bend = steps_and_bends(path(name))
                change = (np.roll(v, -1) ** 2 - v ** 2) / (2 * step)                        # from every point to the next one (cm/s2)
                self.assertLess(-change.min(), CLOSE * line.GENTLY)
                self.assertLess((change / speeding_up(v, bend, MOST_RUB)).max(), CLOSE)
                self.assertLess((v ** 2 * np.abs(bend)).max(), CLOSE * GRIP)
                self.assertLessEqual(v.max(), TOP)

    def test_tc_lin_7_longer_search_never_worse(self) -> None:
        """TC-LIN-7: the long search goes on from the path of the short one, with its handles at other places. Some of its attempts end worse, but it always goes on from the best path so far.

        New since Race Car 11. On the camel board the short search ended with 6.5 to 7.0 s for a lap, only because of where its handles happened to sit.
        """
        for name in BOARDS:
            with self.subTest(name):
                prices = [*path(name).prices, path(name).total]
                self.assertEqual(sorted(prices, reverse=True), prices, "an attempt that ended worse was kept")
                self.assertLessEqual(path(name).total, path(name, more=0).total)

    def test_tc_lin_6_back_on_the_path(self) -> None:
        """TC-LIN-6: a car that is 2 cm beside the path and looks 10 degrees away from it is steered back onto it, wherever that happens, and never too tightly."""
        for name in BOARDS:
            for side in (2.0, -2.0):
                with self.subTest(f"{name}, {side:+.0f} cm"):
                    for begin in range(0, path(name).m, 5):
                        beside, bends = drive_back(path(name), begin, side, math.radians(math.copysign(10, side)))
                        self.assertLess(abs(beside[-1]), ON_PATH_CM, f"from step {begin}")
                        self.assertTrue(-RIGHT < min(bends) and max(bends) < LEFT, f"from step {begin}")


# =====================================================================
# HELPERS
# =====================================================================


class Watched(line.Line):
    """The same search. It only writes down the price of the path from which every new attempt begins: that is when the handles get new places."""

    prices: tuple[float, ...] = ()

    def basis(self, *places) -> None:
        """New places for the handles."""
        self.prices += (getattr(self, "total", math.inf),)
        super().basis(*places)


@functools.lru_cache(maxsize=None)
def board(name: str) -> sim.Board:
    """Makes one of the boards."""
    seed, shape, reverse = BOARDS[name]
    return sim.Board(seed, shape, reverse=reverse)


@functools.lru_cache(maxsize=None)
def path(name: str, shortest: bool = False, more: int = race_driver.WAY_MORE) -> line.Line:
    """Works out the path for one of the boards, with a point about every 2 cm, just as race_driver.py does it.

    shortest: for a car that is as strong and as fast in every bend as on a straight. For this one the shortest way is the fastest.
    more: so often the search goes on from the best path so far. 0 = the short search, all that there was until Race Car 10.
    Until Race Car 7 the driver had one fixed table of what a bend costs, KEEP_V. Since Race Car 8 every car learns that while it drives, so it is asked here
    what a car believes at the start, with the same formula as in best_way() of race_driver.py.
    """
    road, i, car = board(name), some_points(name), lane.Lane().car
    left = [max(car.left(q) - car.held(q) / race_driver.SPEED[-1], 0.2) for q in race_driver.KEEP_BEND]
    grip, keep = (NO_LIMIT, ((-1.0, 1.0), (1.0, 1.0))) if shortest else (GRIP, (race_driver.KEEP_BEND, left))
    out = Watched(*road.mid[i].T, road.way[i], road.half_left[i], road.half_right[i], (0.97 * LEFT, 0.97 * RIGHT), TOP, grip,
                  strong=0.95 * race_driver.SPEED[-1], up=race_driver.UP_S, keep=keep)
    for _ in out.work(more):
        pass
    return out


def some_points(name: str) -> np.ndarray:
    """Returns the numbers of the points of the middle line that lie about 2 cm apart."""
    m = 5 * round(board(name).lap / 10)
    return np.arange(m) * board(name).n // m


def middle(name: str) -> np.ndarray:
    """Returns the way along the dashes as points: x and y."""
    return board(name).mid[some_points(name)]


def steps_and_bends(way: line.Line | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns for every point of a closed way how far it is to the next one (cm) and how much the way bends there (1/cm, + = to the left).

    Points are complex numbers: the difference of two of them is a step, and dividing two steps gives the angle between them.
    """
    points = way.X + 1j * way.Y if isinstance(way, line.Line) else way[:, 0] + 1j * way[:, 1]
    step = np.roll(points, -1) - points
    before = np.roll(step, 1)
    return np.abs(step), np.angle(step / before) / (0.5 * (np.abs(step) + np.abs(before)))


def speeding_up(v: np.ndarray, bend: np.ndarray, rub: float = RUB) -> np.ndarray:
    """Returns how quickly the real car gets faster at full throttle when it drives v cm/s in these bends (cm/s2), as it was measured: a bend makes it weaker. rub: how much, see RUB."""
    return (np.array([POWER * car_model.top_speed(helpers.MOST_GAS, q, rub) for q in bend]) - v) / car_model.UP


def lap_time(way: line.Line | np.ndarray) -> float:
    """Returns how long a lap on this way takes this car at least (s): in every bend as fast as the tyres hold, slower in time before it, and then faster again."""
    step, bend = steps_and_bends(way)
    n = len(step)
    v = np.minimum(TOP, np.sqrt(GRIP / np.maximum(np.abs(bend), 1e-9)))
    from_rest, less = speeding_up(np.zeros(n), bend), 1 / car_model.UP                      # the faster it already is, the less it still gains
    for i in reversed(range(2 * n)):                                # twice round, because the end of a lap is the beginning of the next one
        v[i % n] = min(v[i % n], math.sqrt(v[(i + 1) % n] ** 2 + 2 * line.GENTLY * step[i % n]))
    for i in range(2 * n):
        v[(i + 1) % n] = min(v[(i + 1) % n], math.sqrt(v[i % n] ** 2 + 2 * (from_rest[i % n] - less * v[i % n]) * step[i % n]))
    return float((2 * step / (v + np.roll(v, -1))).sum())


def least_room(name: str) -> float:
    """Returns how near the middle of the car comes to one of the solid lines on its path (cm). Less than 0 = it is over the line."""
    road, way = board(name), path(name)
    middles = np.stack([way.X + AXLE_TO_MIDDLE * np.cos(way.H), way.Y + AXLE_TO_MIDDLE * np.sin(way.H)], 1)
    near = np.array([np.hypot(*(road.mid - q).T).argmin() for q in middles])
    side = ((middles - road.mid[near]) * road.normal[near]).sum(1)                          # cm to the left of the middle of the road
    return float(min((road.half_left[near] - side).min(), (road.half_right[near] + side).min()))


def drive_back(way: line.Line, begin: int, side: float, angle: float) -> tuple[list[float], list[float]]:
    """A car stands beside step `begin` of the path, side cm to the left of it and turned by angle. It does at once what steer() says, every half cm.

    Returns how far beside the path it was on the way, and the bends that it drove.
    """
    th = way.H[begin] + angle
    x, y = way.X[begin] - side * math.sin(way.H[begin]), way.Y[begin] + side * math.cos(way.H[begin])
    at, bend, beside, bends = float(begin), None, [], []
    way.extra = 0.0                                                 # nothing is left of the drive before
    for _ in range(int(BACK_CM / 0.5)):
        bend = way.steer(int(at), x, y, th, bend)
        x, y, th = x + 0.5 * math.cos(th), y + 0.5 * math.sin(th), th + 0.5 * bend
        at, off, _ = way.off(int(at), x, y, th)
        beside.append(off)
        bends.append(bend)
    return beside, bends


if __name__ == "__main__":
    unittest.main()
