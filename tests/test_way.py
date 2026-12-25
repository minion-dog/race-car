"""The best way through a road (TC-WAY): way.py. Pure calculation on made-up roads, no pictures and no car.

Run only this file:  python -m unittest discover -s tests -p test_way.py -v
"""

import unittest

import numpy as np

import helpers  # noqa: F401  (sets the paths)
import boards
import car_model
import sim
from way import STEP, Way, speeds

# =====================================================================
# CONSTANTS
# =====================================================================

ROADS = ((5201, "oval", False), (5202, "bean", True), (5203, "S", False), (5204, "L", False))      # seed, shape, against the clock
LIMITS = 0.97 * car_model.BEND[0], -0.97 * car_model.BEND[-1]       # tightest bend to the left and to the right that this car can drive (1/cm)
ROOM_CM = 1.0                       # so far inside the solid lines the middle of the car must stay: no car follows a plan exactly
BEGIN_CM = 40.0                     # after so much road the way no longer depends on where the car began

# =====================================================================
# PUBLIC
# =====================================================================


class WayTest(unittest.TestCase):
    """The planned way on the whole track of several boards."""

    @classmethod
    def setUpClass(cls) -> None:
        """Works out the best way for every road once and rolls a car along it for two laps."""
        cls.drives = {}
        for seed, shape, reverse in ROADS:
            board = sim.Board(seed, shape, reverse=reverse)
            way, left, right = plan(board)
            cls.drives[f"{shape} {seed}"] = board, left, right, way.roll(0.0, 0.0, 0.0, 2 * way.n * STEP)

    def test_tc_way_1_inside_the_lines(self) -> None:
        """TC-WAY-1: the middle of the car stays inside the two solid lines, all the way round (R4)."""
        for name, (_, left, right, roll) in self.drives.items():
            with self.subTest(name):
                step, side = middle_of_car(roll, len(left))
                late = roll[:, 0] > BEGIN_CM
                self.assertLess(float((side - left[step])[late].max()), -ROOM_CM)
                self.assertLess(float((-side - right[step])[late].max()), -ROOM_CM)

    def test_tc_way_2_inside_the_turning_circle(self) -> None:
        """TC-WAY-2: the way never asks for a tighter bend than the car can drive."""
        for name, (_, _, _, roll) in self.drives.items():
            with self.subTest(name):
                self.assertLessEqual(float(roll[:, 2].max()), LIMITS[0] * 1.001)
                self.assertLessEqual(float(-roll[:, 2].min()), LIMITS[1] * 1.001)

    def test_tc_way_3_shorter_than_the_dashes(self) -> None:
        """TC-WAY-3: the way does not follow the dashes, a lap on it is shorter than a lap along them (R6)."""
        for name, (board, left, _, roll) in self.drives.items():
            with self.subTest(name):
                lap = roll[len(left):]                              # the second lap
                place = np.round(lap[:, 0] / (len(left) * STEP) * board.n).astype(int) % board.n
                points = board.mid[place] + lap[:, 1:2] * board.normal[place]
                length = np.hypot(*np.diff(np.vstack([points, points[:1]]), axis=0).T).sum()
                self.assertLess(length, 0.99 * board.lap)

    def test_tc_way_4_back_to_the_road(self) -> None:
        """TC-WAY-4: a car that stands too far to one side and looks out of the road is led back, and not over the line."""
        half = np.full(60, 6.0)
        straight = Way(np.zeros(60), half, half, LIMITS)
        for sign in (1, -1):
            with self.subTest("left" if sign > 0 else "right"):
                roll = straight.roll(0.0, 3.5 * sign, 0.35 * sign, 100.0)
                _, side = middle_of_car(roll, 60)
                self.assertLess(float(np.abs(side).max()), 6.0)
                self.assertLess(abs(float(side[-1])), 1.5)


class SpeedTest(unittest.TestCase):
    """The speed along a way."""

    def test_tc_way_5_brakes_in_time(self) -> None:
        """TC-WAY-5: fast on the straight, slow in the tight bend, and it brakes before the bend and not harder than it may."""
        slow, fast, brake = 20.0, 40.0, 60.0
        bends = np.zeros(100)
        bends[50:60] = 0.07
        speed = speeds(bends, slow, fast, brake, closed=True)
        self.assertEqual(fast, speed[20])
        self.assertTrue(np.all(speed[50:60] <= slow + 0.01))
        self.assertLess(speed[49], fast)
        harder = speed ** 2 - np.roll(speed, -1) ** 2 - 2 * brake * STEP
        self.assertLess(float(harder.max()), 0.01)


# =====================================================================
# HELPERS
# =====================================================================


def plan(board: sim.Board) -> tuple[Way, np.ndarray, np.ndarray]:
    """Works out the best way for a whole board. Returns it, and the distance to the left and right line at every step of it."""
    n = int(round(board.lap / STEP))
    place = (np.arange(n) + 0.5) * board.n / n
    bends, left, right = (np.interp(place, np.arange(board.n), q) for q in (boards.bend(board.mid), board.half_left, board.half_right))
    return Way(bends, left, right, LIMITS, closed=True), left, right


def middle_of_car(roll: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """The way is that of the rear axle. Returns for every point of it the step of the road and how far the middle of the car is beside the dashes."""
    step = (roll[:, 0] / STEP).astype(int) % n
    return step, roll[:, 1] + sim.MIDDLE * np.gradient(roll[:, 1], roll[:, 0])


if __name__ == "__main__":
    unittest.main()
