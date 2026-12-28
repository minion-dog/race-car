"""The map from above of the last half metre of way (TC-MAP): race_car/scan.py. The first lap uses it to see if the road that it believes fits to everything that was seen.

The road of these tests is straight, the car on it is not: it drives in a bend from one side of it to the other. What the camera would see is worked out, there are no pictures.

Run only this file:  python -m unittest discover -s tests -p test_scan.py -v
"""

import math
import unittest

import numpy as np

import helpers  # noqa: F401  (sets the paths)
import scan
from moments import GAP_CM, HALF_CM

# =====================================================================
# CONSTANTS
# =====================================================================

BEGINS = 0.0, -2.0, 0.3             # the car: cm along the road, cm to the left of its middle, turned to the left (rad)
BENT = -0.03                        # it drives 1 cm from picture to picture and turns by this (rad)
PICTURES = 20                       # then it looks 17 degrees to the right
AHEAD, LEFT = np.meshgrid(np.arange(6.0, 43.0, 0.5), np.arange(34.0, -34.5, -0.5), indexing="ij")        # the cells of the floor in front of the car: cm ahead of its rear axle, cm to the left
SEEN = np.abs(LEFT) < 1.1 * (AHEAD - 3.0)                           # and those that are in the picture
LINE_CM = 0.35                      # half the width of a solid line (cm)
NEAR_CM = 1.0                       # that well the map must know a place (cm)
MIDDLE = np.arange(4.0, 34.0, scan.STEP)                            # the places of a road: so far ahead of the rear axle (cm)
OUT = 0.6                           # the wrong road: it leaves the right one by this angle and crosses a line (rad)

# =====================================================================
# PUBLIC
# =====================================================================


class ScanTest(unittest.TestCase):
    """What the first lap has seen, from above (R2, R5)."""

    def test_tc_map_1_things_stay_where_they_were(self) -> None:
        """TC-MAP-1: at the end some dashes and a piece of each line are beside or behind the car, and not in the picture any more. The map still knows where they are, to 1 cm."""
        own, car = driven()
        own.ready(HALF_CM)
        x, y, _ = own.own()
        behind = 0
        for along in np.arange(3, 8) * GAP_CM:
            a, b = seen_from(car, along, 0.0)
            behind += a < 6.0
            self.assertLess(np.hypot(x - a, y - b).min(), NEAR_CM, f"the dash {along} cm along the road")
        self.assertGreater(behind, 1, "all of them are still in the picture, so this shows nothing")
        for side in (HALF_CM, -HALF_CM):
            for along in (car[0] - 1.0, car[0] + 10.0):
                a, b = seen_from(car, along, side)
                self.assertLess(own.beside(np.array([a]), np.array([b]))[0], NEAR_CM, f"the solid line at {side:+.0f} cm, {along:.0f} cm along the road")

    def test_tc_map_2_keeps_a_road(self) -> None:
        """TC-MAP-2: the map keeps a good road. 10 cm further on it says where this road lies now. When the car has left it, or 50 cm later, it says nothing: too much can have gone wrong since then."""
        for name, pictures, bent, known in (("a bit later", 10, BENT, True), ("beside it", 14, 0.06, False), ("much later", 51, 0.0, False)):
            with self.subTest(name):
                own, car = driven(5)
                own.keep(*seen_from(car, car[0] + np.arange(0.0, 80.0, scan.STEP), 0.0))
                car = driven(pictures, bent, own, car)[1]
                road = own.recall(4.0)
                self.assertEqual(known, road is not None)
                if known:
                    a, b = road
                    beside = car[1] + a * math.sin(car[2]) + b * math.cos(car[2])
                    self.assertLess(np.abs(beside).max(), 0.1, "cm from the middle of the road")

    def test_tc_map_3_which_road_fits(self) -> None:
        """TC-MAP-3: the road through the dashes, between the two lines, fits to the map. A road that turns away from it and crosses a line does not. When nothing was seen yet, no road fits: then the map does not say anything."""
        own, car = driven()
        turned = car[2]
        right = seen_from(car, car[0] + MIDDLE, 0.0)
        wrong = seen_from(car, car[0] + MIDDLE, np.maximum(MIDDLE - 10.0, 0.0) * math.tan(OUT))
        own.ready(HALF_CM)
        (fits, dashes), (fits_not, _) = own.judge(*right, HALF_CM, GAP_CM), own.judge(*wrong, HALF_CM, GAP_CM)
        self.assertLess(fits, 0.0, turned)
        self.assertGreater(len(dashes), 4, "it did not go through the dashes")
        self.assertGreater(fits_not, 0.0)
        empty = scan.Scan()
        empty.sits(AHEAD, LEFT, SEEN)
        empty.ready(HALF_CM)
        self.assertGreater(empty.judge(*right, HALF_CM, GAP_CM)[0], 0.0, "it knows nothing and says that the road fits")


# =====================================================================
# HELPERS
# =====================================================================


def driven(pictures: int = PICTURES, bent: float = BENT, own: scan.Scan | None = None, car: tuple[float, float, float] = BEGINS) -> tuple[scan.Scan, tuple[float, float, float]]:
    """The car drives 1 cm from picture to picture, and turns by `bent` (rad). Returns the map, and where the car is then: cm along the road, cm to the left of its middle, how far it is turned to the left (rad)."""
    if own is None:
        own = scan.Scan()
        own.sits(AHEAD, LEFT, SEEN)
    (x, y, way) = car
    for _ in range(pictures):
        x, y, way = x + math.cos(way + bent / 2), y + math.sin(way + bent / 2), way + bent
        beside = y + AHEAD * math.sin(way) + LEFT * math.cos(way)   # every cell: cm to the left of the middle of the road
        a, b = seen_from((x, y, way), np.arange(-20, 40) * GAP_CM, 0.0)
        near = (a > 7.0) & (np.hypot(a, b) < 40.0) & (np.abs(b) < 1.1 * (a - 3.0))
        own.add(1.0, bent, np.abs(np.abs(beside) - HALF_CM) < LINE_CM, a[near], b[near])
    return own, (x, y, way)


def seen_from(car: tuple[float, float, float], along: np.ndarray | float, left: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Where a place of the road lies for this car: cm ahead of its rear axle, cm to its left."""
    x, y, way = car
    return (along - x) * math.cos(way) + (left - y) * math.sin(way), (left - y) * math.cos(way) - (along - x) * math.sin(way)


if __name__ == "__main__":
    unittest.main()
