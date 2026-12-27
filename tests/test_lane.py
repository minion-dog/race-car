"""What the car believes of the road in its first lap (TC-LAN): race_car/lane.py. The dashes that it has seen are given, no camera and no drive is needed.

Run only this file:  python -m unittest discover -s tests -p test_lane.py -v
"""

import unittest

import numpy as np

import helpers  # noqa: F401  # sets the paths
import lane

# =====================================================================
# CONSTANTS
# =====================================================================

GAP_CM, HALF_CM = 4.5, 6.0          # from the middle of one dash to the next, and from the dashes to the solid lines (cm)
NOW = 1000.0                        # the clock of the car (s)
TIGHT_CM, GENTLE_CM = (12.0, 20.0), 40.0                            # radius of two tight turns and of a gentle bend (cm)
PAST_CM, MOST_BEND = 12.0, 0.04     # so far past the last dash is looked at; there the road is a guess, and it must not bend more than this (1/cm)
EXACT = 0.03                        # a direction must be right to this (rad)
WIDTH, HEIGHT, HORIZON = 640, 360, 185                              # the picture of the camera; the floor is only in the rows below the horizon
FRAME_S = 1 / 29                    # the camera of this car sends 29 pictures a second
LEFT, RIGHT = 0, 1                  # the two solid lines, as lane.py counts them

# =====================================================================
# PUBLIC
# =====================================================================


class GuessTest(unittest.TestCase):
    """The first lap: past the last dash that it sees the road is a guess (R2, R5)."""

    def test_tc_lan_1_guesses_a_gentle_bend(self) -> None:
        """TC-LAN-1: the known road ends in the middle of a turn. Past the last dash the car guesses that it goes on to the same side, but with a bend of 0.04 at the most (radius 25 cm). A gentle bend goes on as it is.

        In 51 real first laps the road 12 cm further on lay 5.9 cm (median) beside a guess that kept the whole bend, and 4.2 cm beside this one.
        """
        for radius in (*TIGHT_CM, GENTLE_CM):
            for side in (1, -1):
                with self.subTest(radius=radius, side="left" if side > 0 else "right"):
                    at = np.arange(8) * GAP_CM
                    way = at / radius
                    own = seen(np.stack([radius * np.sin(way), side * radius * (1 - np.cos(way))], 1), 5 * GAP_CM)
                    (_, _, direction, _), known = own.path(8.0, 40.0)       # a point every half centimetre, from 8 cm behind the car on
                    last = int((8.0 + known) * 2)
                    turned = side * (direction[last + int(2 * PAST_CM)] - direction[last])
                    self.assertAlmostEqual(min(1 / radius, MOST_BEND) * PAST_CM, turned, delta=EXACT)


class SolidLineTest(unittest.TestCase):
    """The first lap: the car follows the two solid lines from picture to picture, they say where the road goes (R2, R6)."""

    def test_tc_lan_2_line_of_the_other_side(self) -> None:
        """TC-LAN-2: in a U-turn the car followed its right line round the end of the turn, and so into the left line, the wrong way round. On the straight road behind it, it lets go of that line at once, and in the next picture it has found its own right line again.

        That was so in 3.6 % of the pictures of 51 real first laps. Until Race Car 16 the car went on following such a line.
        """
        at = np.arange(-6, 10) * GAP_CM + 27.0
        own = seen(np.stack([at, np.zeros(len(at))], 1), 27.0 - at[0])
        own.X[:3] = 0.0, 0.0, 0.0                                   # the rear axle of the car, it looks along the road
        near = (at > 5) & (at < 30)                                 # these dashes are in the picture
        x, y = at[near] - lane.AHEAD, np.zeros(near.sum())
        far = np.arange(4.0, 40.0)
        own.rim = [None, (np.stack([far[::-1], np.full(len(far), HALF_CM)], 1), NOW)]
        sides = []
        for k in (1, 2):
            own.follow_lines(two_lines(), x, y, np.hypot(x, y), np.flatnonzero(near), NOW + k * FRAME_S)
            sides.append([None if q is None else round(float(np.median(np.asarray(q[0])[:, 1])), 1) for q in own.rim])
        self.assertIsNone(sides[0][RIGHT], f"cm to the left of the dashes: {sides}")
        self.assertAlmostEqual(-HALF_CM, sides[1][RIGHT], delta=0.5)
        self.assertAlmostEqual(HALF_CM, sides[1][LEFT], delta=0.5)


# =====================================================================
# HELPERS
# =====================================================================


def seen(dashes: np.ndarray, at: float) -> lane.Lane:
    """Returns the memory of a car in its first lap that has surely seen these dashes, one after the other. at = its place on the road, cm from the first dash."""
    own, n = lane.Lane(), len(dashes)
    own.p, own.s = np.array(dashes, float), np.r_[0.0, np.cumsum(np.hypot(*np.diff(dashes, axis=0).T))]
    own.L, own.n, own.hit, own.sure, own.miss = np.tile(np.eye(2) * 6.0, (n, 1, 1)), np.full(n, 9), np.ones(n), np.full(n, 9), np.zeros(n, int)
    own.gap, own.half, own.quality, own.at, own.car.t = GAP_CM, [HALF_CM, HALF_CM], 1.0, at, NOW
    return own


def two_lines() -> np.ndarray:
    """Returns the ink in the picture of the camera when the car stands on a straight road: only the two solid lines."""
    column, row = np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HORIZON, HEIGHT) + 0.5)
    ahead, left = lane.floor(column, row)
    ink = np.zeros((HEIGHT, WIDTH), np.uint8)
    ink[HORIZON:] = 255 * ((ahead > 0) & (ahead < 70) & (np.abs(np.abs(left) - HALF_CM) < 0.35))
    return ink


if __name__ == "__main__":
    unittest.main()
