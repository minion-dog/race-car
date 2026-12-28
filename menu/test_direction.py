"""Tests of the direction sign (TC-WAY-1 to 5): python -B test_direction.py. Run it inside a packed folder (pack.py)"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "race_car")]
sys.path.insert(0, str(HERE.parent / "race_car"))
import direction  # noqa: E402

S = np.arange(0, 2 * math.pi, 0.05)
ROAD = np.stack([60 * np.cos(S) + 12 * np.cos(3 * S), 40 * np.sin(S)], 1)          # turns to both sides, once around to the left
ROAD = np.vstack([ROAD, ROAD[:1]])


def cars(P):
    d = np.gradient(P, axis=0)
    return np.column_stack([P, np.arctan2(d[:, 1], d[:, 0])])


class DirectionTest(unittest.TestCase):
    def words(self, road, trip):
        way = direction.Way()
        return [way.see(road, c) for c in trip]

    def test_1_both_ways(self):
        """However the program stores its road, only the way the car drives counts"""
        for road in (ROAD, ROAD[::-1]):
            self.assertEqual(set(self.words(road, cars(ROAD))), {1})
            self.assertEqual(set(self.words(road, cars(ROAD[::-1]))), {-1})

    def test_2_a_reverse_changes_nothing(self):
        c = cars(ROAD)
        self.assertEqual(set(self.words(ROAD, [*c[:40], *c[40:25:-1], *c[25:]])), {1})

    def test_3_turned_round_by_hand(self):
        c, way = cars(ROAD), direction.Way()
        for q in c[:40]:
            way.see(ROAD, q)
        back = [way.see(ROAD, (*q[:2], q[2] + math.pi)) for q in c[39::-1]]
        self.assertEqual((back[0], back[-1]), (1, -1))

    def test_4_not_known(self):
        """No whole loop yet, a road like an 8, no car: nothing is shown"""
        eight = np.stack([60 * np.sin(S), 30 * np.sin(2 * S)], 1)
        self.assertEqual(set(self.words(None, cars(ROAD))), {0})
        self.assertEqual(set(self.words(np.vstack([eight, eight[:1]]), cars(ROAD))), {0})
        self.assertEqual(direction.Way().see(ROAD, None), 0)

    def test_5_the_sign_is_only_under_the_map(self):
        i = dict(word="RACE", v=50, steer=0, throttle=0, car=tuple(cars(ROAD)[20]), mid=ROAD, edges=[], closed=True)
        img, clock = np.full((720, 1280, 3), 120, np.uint8), lambda: 1.0
        a, b = direction.WayHud(clock).draw(img, i), direction.Hud(clock).draw(img, i)
        y, x = np.nonzero((a != b).any(2))
        self.assertTrue(len(y) > 500 and y.min() > 245 and y.max() < 300 and x.min() > 1000)
        self.assertTrue((direction.WayHud(clock).draw(img, dict(i, closed=False)) == direction.Hud(clock).draw(img, dict(i, closed=False))).all())


if __name__ == "__main__":
    unittest.main()