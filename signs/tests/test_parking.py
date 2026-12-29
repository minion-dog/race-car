"""The sign P: two cars stand side by side, and our car drives slowly between them, or says that it is no place to park. First the parts, calculated; then whole drives in the simulation (parking_lot.py). Without the real car.
Run: python -m unittest discover -s signs/tests"""
import math
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("RACE_OTHERS", "1")                  # the eyes of the race program for other cars
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(q) for q in (HERE, HERE.parent) if str(q) not in sys.path]
import numpy as np  # noqa: E402

from parking_lot import Lot  # noqa: E402  (first: it finds the folders of the race program and of the simulation)

import parking  # noqa: E402
import rules  # noqa: E402
from lane import LENS  # noqa: E402
from sign_driver import SignDriver  # noqa: E402
from test_rules import drive  # noqa: E402

WAYS = (parking.SIDE - np.arange(2 * parking.SIDE + 1)) * parking.FINE
TIGHT = 0.055, 0.080                                       # the sharpest bends of our car to the left and to the right (1/cm)


def block(x, y, wide=3.3, deep=7.0):
    """Something that stands x cm ahead of the lens (its near side) and y cm to the left (its middle): its corners"""
    return np.array([(x, y + wide / 2), (x, y - wide / 2), (x + deep, y - wide / 2), (x + deep, y + wide / 2)])


def outline(*blocks, edge=None):
    """What Eye.feet() would say: how far away something stands in every direction. edge = there the board ends (cm ahead)"""
    out = np.full(len(WAYS), np.inf) if edge is None else edge / np.cos(WAYS)
    for q in blocks:
        for a, b in zip(q, np.roll(q, -1, 0)):
            d, n = b - a, np.stack([np.cos(WAYS), np.sin(WAYS)], 1)
            cross = n[:, 0] * d[1] - n[:, 1] * d[0]
            with np.errstate(divide="ignore", invalid="ignore"):
                r, k = (a[0] * d[1] - a[1] * d[0]) / cross, (a[0] * n[:, 1] - a[1] * n[:, 0]) / cross
            out = np.where((r > 0) & (k >= 0) & (k <= 1) & (r < out), r, out)
    return out


class Parts(unittest.TestCase):
    def test_tc_sgn_65_two_cars_side_by_side(self):
        """TC-SGN-65: it finds the two cars that stand side by side and measures the space between them. The phone with the sign is no car, nor is the edge of the board behind the phone (both mistakes were made on 29 Dec: it wanted to park
        where nothing stood). One or two directions in which it sees nothing do no harm (there it crashed)."""
        for x, y, wide in ((30, 0, 6.8), (22, -11, 6.8), (40, 12, 5.0), (15, 3, 8.0)):
            cars = block(x, y + (wide + 3.3) / 2), block(x, y - (wide + 3.3) / 2)
            away = outline(*cars)
            holes = away.copy()
            holes[np.flatnonzero(np.isfinite(away))[[5, 6, -7]]] = np.inf
            for seen in (away, holes):
                two = parking.side_by_side(WAYS, seen)
                self.assertIsNotNone(two, "two cars %d cm ahead, %d cm to the left" % (x, y))
                self.assertTrue(all(np.isfinite(P).all() for P in two), "a hole is no point of the outline")
                a, b, c, d = parking.corners(*two)
                self.assertAlmostEqual(math.hypot(*(b - c)), wide, delta=0.4)
                self.assertLess(math.hypot(*((b + c) / 2 - (x, y))), 0.6)
        car, phone = block(30, 6), block(31, -5, 7.0, 1.0)
        self.assertIsNotNone(parking.side_by_side(WAYS, outline(car, phone)), "without its place the phone looks like a car")
        self.assertIsNone(parking.side_by_side(WAYS, outline(car, phone), (31.0, -5.0)))
        for edge in (32.0, 36.0, 60.0):
            self.assertIsNone(parking.side_by_side(WAYS, outline(phone, edge=edge), (31.0, -5.0)), "only the phone, and the board ends at %d cm" % edge)
        self.assertIsNone(parking.side_by_side(WAYS, outline(car, edge=45.0)))
        three = outline(block(30, 11.5), block(30, 3.7), block(30, -6.6))
        a, b, c, d = parking.corners(*parking.side_by_side(WAYS, three, None, (np.array([30.0, -1.4]), 7.0)))
        self.assertAlmostEqual(float((b + c)[1] / 2), -1.45, delta=0.4, msg="with three cars it keeps to the space that it knows")

    def test_tc_sgn_66_near_looks_count(self):
        """TC-SGN-66: it remembers the space on the floor. From far everything seems nearer when the camera is tilted a bit; what it sees from near puts that right. And when it has rolled back further than it thought, it finds the space again."""
        to, mouth, wide = 0.1, np.array([60.0, 5.0]), 6.8
        side = np.array([-math.sin(to), math.cos(to)])
        true = [mouth + side * q for q in (wide / 2 + 3.3, wide / 2, -wide / 2, -wide / 2 - 3.3)]

        def look(x, y, way, tilt=0.008):
            c, s, out = math.cos(way), math.sin(way), []
            for q in true:
                d = q - (x + parking.AHEAD * c, y + parking.AHEAD * s)
                p = np.array([d[0] * c + d[1] * s, d[1] * c - d[0] * s])
                r = math.hypot(*p)
                out.append(p * (1 - tilt * r / LENS[6]))
            return out
        gap = parking.Gap()
        for x in np.arange(8.0, 44.0, 0.8):
            gap.add(look(x, 0.0, 0.0), (x, 0.0, 0.0))
        middle, way, w = gap.place()
        self.assertLess(math.hypot(*(middle - mouth)), 1.2, "the middle of the space")
        self.assertAlmostEqual(way, to, delta=0.06)
        self.assertAlmostEqual(w, wide, delta=0.5)
        s, e, turn = gap.seen_from(44.0, 0.0, 0.0)
        self.assertAlmostEqual(s, (44 - 60) * math.cos(to) - 5 * math.sin(to), delta=1.2)
        self.assertAlmostEqual(e, -5 * math.cos(to) + 16 * math.sin(to), delta=0.6)
        self.assertAlmostEqual(turn, -to, delta=0.06)
        for i in range(30):                                # it rolls back 24 cm and believes that it is 12
            gone = min(i, 20) / 20
            gap.add(look(44.0 - 24 * gone, 0.0, 0.0, 0.0), (44.0 - 12 * gone, 0.0, 0.0))
        s, e, _ = gap.seen_from(32.0, 0.0, 0.0)
        self.assertAlmostEqual(s, (20 - 60) * math.cos(to) - 5 * math.sin(to), delta=2.0)
        self.assertAlmostEqual(gap.place()[2], wide, delta=0.6)

    def test_tc_sgn_67_way_in_the_head(self):
        """TC-SGN-67: before it drives in it tries the way in its head. Straight before the space: at once. Too near for the bend: first back, and only so far that it fits. Left and right are the same. Far too far to the side: no."""
        cm, side, room = parking.plan(-40.0, 0.0, 0.0, 6.8, TIGHT)
        self.assertEqual((cm, side), (0.0, 0))
        self.assertAlmostEqual(room, (6.8 - parking.WIDE) / 2, delta=0.05)
        for s, e, turn in ((-17, 11, 0.0), (-18, -11, 0.0), (-20, 8, 0.4), (-22, 14, 0.05)):
            self.assertLess(parking.way_in(s, e, turn, 6.8, TIGHT), 0.35, "from %d cm before it, %d cm to the side, there is no good way" % (-s, e))
            cm, side, room = parking.plan(s, e, turn, 6.8, TIGHT)
            self.assertTrue(6 <= cm <= parking.BACK_MOST)
            self.assertGreater(room, 0.9)
            self.assertAlmostEqual(parking.way_in(*parking.way_back(s, e, turn, cm, side, TIGHT), 6.8, TIGHT), room, delta=1e-6)
            same = 0.06, 0.06
            a, b = parking.plan(s, e, turn, 6.8, same), parking.plan(s, -e, -turn, 6.8, same)
            self.assertEqual((a[0], a[1]), (b[0], -b[1]))
            self.assertAlmostEqual(a[2], b[2], delta=1e-6)
        x, y, way = parking.way_back(-30.0, 5.0, 0.0, 12.0, 1, TIGHT)
        self.assertTrue(x < -40 and way < -0.5, "backwards with the wheels to the left it turns to the right")
        self.assertLess(parking.plan(-20.0, 60.0, 0.0, 6.8, TIGHT)[2], parking.TOUCH)
        self.assertLess(parking.way_in(-40.0, 0.0, 0.0, 3.0, TIGHT), 0.0, "our car is wider than this space")
        cm, side = parking.face_it(-25.0, 12.0, 0.5, TIGHT)
        s, e, way = parking.way_back(-25.0, 12.0, 0.5, cm, side, TIGHT)
        self.assertLess(abs(math.atan2(-e, -s) - way), parking.FACES, "then it faces the space")

    def test_tc_sgn_68_slow_near_the_sign(self):
        """TC-SGN-68: near the sign P the car is slow, but it does not stand because of the sign alone. When it has parked, or it was no place for us, the sign has had its turn. In the next lap it counts again."""
        r, out = drive(lambda t, cm: [("parking", 150.0)], 12, fast=60, sight=60.0)
        near = [v for t, cm, v, _, _ in out if 115 < cm < 145]
        self.assertTrue(near and max(near) < rules.PARK_V + 3 and min(near) > 15, "between %.0f and %.0f cm/s before the sign" % (min(near), max(near)))
        self.assertGreater(out[-1][2], 55, "behind it, it is fast again")
        self.assertFalse(r.parking)
        r, n, seen = rules.Rules(), 0, []
        for i in range(500):
            cm = 0.6 * i
            r.see(0.04 * i, cm, 15.0, [("parking", q - cm) for q in (60.0, 260.0) if 8 < q - cm < 50], 200.0)
            if r.parking and 38 < cm % 200 < 42:
                r.parked()
                self.assertFalse(r.parking)
                n += 1
            seen.append((cm, r.parking))
        self.assertEqual(n, 2, "once in every lap")
        self.assertFalse(any(on for cm, on in seen if 45 < cm < 200))


class WholeDrives(unittest.TestCase):
    """In the simulation: it starts 1.5 m before the two cars"""

    def setUp(self):
        keep = LENS[:]
        self.addCleanup(lambda: LENS.__setitem__(slice(None), keep))

    def go(self, seed, side, wide, turn=0.0, seconds=26.0, **more):
        """-> (the board with the cars, our driver, all words about parking)"""
        d = SignDriver(auto=True)
        self.assertIsNotNone(d.others, "without the eyes for other cars it cannot find a place")
        lot, said = Lot(d, seed, at=150.0, side=side, wide=wide, turn=turn, **more), []
        lot.start(0.5, False)
        while lot.t < seconds:
            lot.run(0.1)
            word = d.parking.says(d.t_obeyed or 0.0)
            if word and word not in said:
                said.append(word)
            if d.parking.phase == "parked" or word.startswith("NO"):
                break
        return lot, d, said

    def parks(self, seed, side, wide, **more):
        lot, d, said = self.go(seed, side, wide, **more)
        self.assertEqual(d.parking.phase, "parked", said)
        lot.run(1.5)
        s, e, turn = lot.stands_at()
        self.assertGreater(lot.closest(), 0.0, "it touched a car")
        self.assertTrue(-0.5 < s < 4.5, "it stands %.1f cm behind the line of the near sides" % s)
        self.assertLess(abs(e), 1.6)
        self.assertLess(abs(turn), 0.21)
        self.assertEqual(said[-1], "PARKED between the two cars", said)
        about = [float(q.split()[2]) for q in said if q.endswith("drives in")]
        self.assertTrue(about and all(abs(q - wide) < 1.5 for q in about), "%s, and it is %.1f cm" % (said, wide))
        x, y = lot.pose()[:2]
        lot.run(2.0)
        self.assertLess(math.hypot(lot.pose()[0] - x, lot.pose()[1] - y), 0.5, "it stays there")

    def test_tc_sgn_69_beside_the_road(self):
        """TC-SGN-69: two cars side by side to the right of the road, the sign P to the left of it: our car drives in between them, touches nobody and stands there, straight and in the middle."""
        self.parks(6, -13.0, 6.8)

    def test_tc_sgn_73_left_of_the_road(self):
        """TC-SGN-73: the same with the two cars to the left of the road and the sign to the right of it."""
        self.parks(21, 12.0, 7.5, sign=(4.0, -10.5))

    def test_tc_sgn_74_on_the_road(self):
        """TC-SGN-74: the two cars stand on the road itself, and the sign P stands behind the space, between them: it drives in just the same."""
        self.parks(4, 0.0, 6.8, sign=(10.5, 0.0))

    def test_tc_sgn_76_diagonal(self):
        """TC-SGN-76: the two cars stand diagonally, turned by 26 degrees towards the road, as in many car parks: it comes in just the same."""
        self.parks(6, -13.0, 6.8, turn=-0.45)

    def test_tc_sgn_70_too_narrow(self):
        """TC-SGN-70: the space beside the road is too narrow: it says how wide it is, does not touch a car and drives on."""
        lot, d, said = self.go(5, -13.0, 4.6)
        self.assertRegex(said[-1], r"NO PARKING: only [345]\.\d cm")
        self.assertFalse(d.parking.drives)
        s = lot.stands_at()[0]
        lot.run(3.0)
        self.assertGreater(math.hypot(lot.stands_at()[0] - s, lot.stands_at()[1]), 25.0, "it drives on")
        self.assertGreater(lot.closest(), 1.0)

    def test_tc_sgn_71_closed_road(self):
        """TC-SGN-71: the two cars stand on the road, and there is no room between them or beside them: our car says so and stays standing before them. When they are gone it drives on."""
        lot, d, said = self.go(5, 0.0, 4.2)
        self.assertRegex(said[-1], r"NO PARKING: only [345]\.\d cm")
        lot.run(1.0)
        self.assertEqual(d.info["car"], said[-1], "the big words on the screen")
        s = lot.stands_at()[0]
        lot.run(5.0)
        self.assertLess(abs(lot.stands_at()[0] - s), 0.5, "it stands")
        self.assertGreater(lot.closest(), 3.0)
        lot.others, lot.painters = [], []
        lot.run(6.0)
        self.assertGreater(max(lot.seen_from(*q[1:4])[0] for q in lot.path), 20.0, "the road is free again, and it does not drive on")

    def test_tc_sgn_72_no_two_cars(self):
        """TC-SGN-72: a sign P with nothing beside it, or with one car only: no place to park. It says so, touches nothing and drives on along its road."""
        for cars in ((), ("red",)):
            with self.subTest(cars=len(cars)):
                lot, d, said = self.go(6, -13.0, 6.8, cars=cars)
                self.assertEqual(said[-1], "NO PARKING: no two cars side by side")
                lot.run(2.0)
                self.assertFalse(d.parking.drives)
                self.assertGreater(lot.closest(), 1.0)
                b, (x, y) = lot.board, lot.pose()[:2]
                self.assertLess(np.hypot(*(b.mid - (x, y)).T).min(), 5.0, "it is still on its road")


if __name__ == "__main__":
    unittest.main()
