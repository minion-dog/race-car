"""The car drives towards a sign that is drawn into its pictures, and obeys: the whole way from the picture to the speed. A straight road, a car that brakes like the real one (160 cm/s2, 0.15 s late).
Drawn pictures and a calculated car are not the real car: README.md says what was tried with real ones. Run: python -m unittest discover -s signs/tests"""
import math
import os
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
os.environ.setdefault("RACE_OTHERS", "1")
os.environ.setdefault("RACE_SMALL", "1")
import cards  # noqa: E402
import rules  # noqa: E402
import test_signs  # noqa: E402
from test_driver import OnTheRoad, Straight, race_driver, sign_driver  # noqa: E402

DT = 1 / 25


def street_light(shines):
    """A traffic light as in the street: a black box without a frame, shines = 0, 1, 2 (top, middle, bottom lamp)"""
    n = cards.SIDE
    img, there = np.zeros((n, n, 3), np.uint8), np.zeros((n, n), np.uint8)
    cv2.rectangle(there, (int(0.3 * n), 0), (int(0.7 * n), n - 1), 255, -1)
    img[there > 0] = 25
    for k, y in enumerate((0.19, 0.5, 0.81)):
        color = ((40, 40, 250), (40, 210, 255), (90, 230, 60))[k] if k == shines else (48, 48, 48)
        cv2.circle(img, (n // 2, int(y * n)), int(0.135 * n), color, -1, cv2.LINE_AA)
    return img, there


def figure():
    """A toy figure: two legs, a body, a head"""
    n = cards.SIDE
    img, there = np.zeros((n, n, 3), np.uint8), np.zeros((n, n), np.uint8)
    for m, color in ((img, None), (there, 255)):
        for x0, y0, x1, y1, c in ((0.24, 0.55, 0.42, 1.0, (70, 50, 40)), (0.58, 0.55, 0.76, 1.0, (70, 50, 40)), (0.2, 0.22, 0.8, 0.58, (40, 60, 90))):
            cv2.rectangle(m, (int(x0 * n), int(y0 * n)), (int(x1 * n), int(y1 * n)), color or c, -1)
        cv2.circle(m, (n // 2, int(0.12 * n)), int(0.11 * n), color or (90, 130, 170), -1)
    return img, there


def red_box():
    """A red carton with a white label"""
    n = cards.SIDE
    img = np.full((n, n, 3), (40, 30, 200), np.uint8)
    cv2.rectangle(img, (n // 4, n // 4), (3 * n // 4, int(0.67 * n)), (235, 235, 235), -1)
    return img, np.full((n, n), 255, np.uint8)


class Drive:
    """One drive along a straight road. things(t, s) = what stands there after t seconds, when the car has driven s cm"""

    def __init__(self, things, v=45.0, seconds=12.0, until=160.0, seed=0):
        sign_driver.LENS[:] = test_signs.LENS              # every start takes over half of how crooked the camera sat before
        D = self.D = OnTheRoad()
        sign_driver.LENS[:] = test_signs.LENS
        x = np.arange(1200) * 0.5
        D.road = dict(x=x, y=0 * x, th=0 * x, k=0 * x, s0=0.0, way=Straight(), ring=None, at=0.0, known=595.0), 50.0, 595.0, 50.0
        rng, s, now, asked, old = np.random.default_rng(seed), 0.0, v, [], 0.0
        self.log = []                                      # (time, cm, speed, most, word)
        for i in range(int(seconds / DT)):
            t = i * DT
            img = test_signs.film(test_signs.EYE.put(test_signs.room(rng), (s, 0.0, 0.0), things(t, s))[0], rng)
            D.lane.X[:5] = old, 0.0, 0.0, now, 0.0
            D.cm = D.lane.at = old
            D.road[0]["at"] = old
            clean = D.obey(img, t)
            if D.people_card is not None and D.others is not None:
                D.lane.X[0] = D.lane.at = s
                D.others.look(clean, t, sign_driver.LENS, sign_driver.near_road(sign_driver.Further(D), 0.0, 0.0, race_driver.HALF))
                D.beside_sign(t)
            D.t_seen, old = t, s
            self.log.append((t, s, now, D.rules.most, D.rules.word))
            asked.append(D.rules.most)
            want = v if len(asked) < 6 or asked[-5] is None else min(asked[-5], v)
            for _ in range(4):
                now += min(max(want - now, -160 * DT / 4), 110 * DT / 4)
                s += max(now, 0.0) * DT / 4
            if s > until:
                break

    def stood(self):
        """[(cm where it stood, for how many s)]"""
        out = []
        for t, s, v, *_ in self.log:
            if v < 2 and (not out or s - out[-1][0] > 2):
                out.append([s, 0.0])
            if v < 2:
                out[-1][1] += DT
        return [tuple(q) for q in out]

    def speed(self, a, b):
        return [v for _, s, v, *_ in self.log if a <= s <= b]


def card(name, size, middle, at=100.0, left=10.0):
    return cards.sign(name, at, left, math.pi, size=size, up=middle - size / 2, back="phone")


def plate(drawing, wide, high, at, left, up=0.0):
    return cards.Plate(at, left, math.pi, wide, high, up, drawing)


def somebody(at, left):
    """A figure of 6 cm beside the road. It is as wide from every side, so its drawing is turned to where the car stands"""
    return cards.Plate(at, left, math.atan2(-left, -20.0), 3.6, 6.0, 0.0, figure())


class Approach(unittest.TestCase):
    def test_tc_sgn_38_any_size(self):
        """TC-SGN-38: a STOP sign on a phone can have any size. With 6, 4, 2.5 and 1.6 cm the car finds out its real size while it drives (to an eighth), stands 2 seconds 10 to 26 cm before it, only once, and goes on."""
        for name, size, middle, left in (("stop", 6.0, 3.8, 10.0), ("stop_hand", 4.0, 7.0, -11.0), ("stop_hand", 2.5, 7.0, 10.0), ("stop", 2.5, 5.0, -10.0), ("stop_hand", 1.6, 7.0, 10.0)):
            sizes, q = [], card(name, size, middle, left=left)

            def there(t, s, q=q):
                return [q]
            drive = Drive(there)
            stood = drive.stood()
            self.assertEqual(len(stood), 1, "%s %.1f: %s" % (name, size, stood))
            self.assertTrue(10 < 100 - stood[0][0] < 26 and 1.7 < stood[0][1] < 2.6, "%s %.1f: %s" % (name, size, stood))
            self.assertGreater(drive.log[-1][1], 120)
        D = Drive(lambda t, s: [card("stop_hand", 2.5, 7.0)], until=70.0).D
        sizes = [q.size for q in D.cards]
        self.assertEqual(len(sizes), 1)
        self.assertLess(abs(sizes[0] - 2.5), 0.32)

    def test_tc_sgn_39_on_the_wall(self):
        """TC-SGN-39: a real STOP sign on the wall, or a card that hangs too high, looks like a small sign near the car. The car never stands for it."""
        for size, middle, at, left in ((30.0, 60.0, 330.0, 40.0), (6.0, 17.0, 100.0, 5.0), (6.0, 28.0, 100.0, -5.0)):
            drive = Drive(lambda t, s: [cards.sign("stop", at, left, math.pi, size=size, up=middle - size / 2)], until=130.0)
            self.assertEqual(drive.stood(), [], "%.0f cm big, %.0f cm high" % (size, middle))
            self.assertFalse([w for *_, w in drive.log if w.startswith("STOP")])

    def test_tc_sgn_40_street_light(self):
        """TC-SGN-40: a traffic light as in the street, 5 cm high on a phone, without our blue frame: at red the car stands until it is green, at green it drives on."""
        def there(t, s):
            return [plate(street_light(0 if t < 6 else 2), 4.0, 4.0, 100.0, 10.0, 4.0)]
        drive = Drive(there)
        stood = drive.stood()
        self.assertEqual(len(stood), 1, stood)
        self.assertTrue(12 < 100 - stood[0][0] < 34, stood)
        self.assertLess(abs(stood[0][1] - (6.3 - next(t for t, _, v, *_ in drive.log if v < 2))), 0.5)
        self.assertGreater(drive.log[-1][1], 120)
        self.assertEqual(Drive(lambda t, s: [plate(street_light(2), 4.0, 4.0, 100.0, 10.0, 4.0)]).stood(), [])

    def test_tc_sgn_41_triangles(self):
        """TC-SGN-41: at the warning triangles for people and for a bump the car is slow from the sign on until 30 cm behind it, it does not stand, and then it is as fast as before."""
        for name, most in rules.SLOW.items():
            drive = Drive(lambda t, s: [card(name, 3.0, 7.0)], v=60.0)
            self.assertEqual(drive.stood(), [])
            self.assertLess(max(drive.speed(98, 124)), most + 4, name)
            self.assertGreater(max(drive.speed(145, 160)), 50, name)

    def test_tc_sgn_42_somebody_waits(self):
        """TC-SGN-42: if somebody stands beside the triangle for people, the car waits before the sign until they are gone, also when nobody is on the road. Somebody on the other side of the road, or beside another sign, does not stop it."""
        waits = lambda left, name="people", at=96.0: Drive(lambda t, s: [card(name, 3.0, 7.0)] + ([somebody(at, left)] if t < 7 else []))
        for left, at in ((16.0, 96.0), (17.0, 100.0)):
            drive = waits(left, at=at)
            stood = drive.stood()
            self.assertEqual(len(stood), 1, stood)
            self.assertGreater(100 - stood[0][0], 16)
            self.assertTrue(7 < next(t for t, s, v, *_ in drive.log if s > stood[0][0] + 1) < 9.5, "%.0f cm to the left: %s" % (left, stood))
        self.assertIn("SOMEBODY WANTS TO CROSS: waits", [w for *_, w in drive.log])
        self.assertEqual(waits(-10.0).stood(), [])
        self.assertEqual(waits(16.0, "bump").stood(), [])

    def test_tc_sgn_43_not_for_ever(self):
        """TC-SGN-43: it does not wait longer than 20 seconds: maybe it is no person at all."""
        R, cm, t = rules.Rules(), 80.0, 0.0
        while t < 40 and R.most in (None, 0.0) or t < 1:
            R.somebody(t)
            R.see(t, cm, 0.0, [("people", 20.0, 1, 18.0)])
            t += DT
        self.assertTrue(rules.PATIENT_S - 1 < t < rules.PATIENT_S + 2, t)
        self.assertGreater(R.most, 20)

    def test_tc_sgn_44_same_card(self):
        """TC-SGN-44: a small sign seems far away at first. When its real place is known, the car does not stop a second time at the place where it only seemed to be."""
        R, stood, cm, v = rules.Rules(), 0, 0.0, 45.0
        for i in range(600):
            t, real = i * DT, 60.0
            seems = (real - cm) * (2.4 if cm < 20 else 1.0)
            R.see(t, cm, v, [("stop", seems, 7, 18.0)] if real - cm > 5 else [])
            new = 45.0 if R.most is None else min(R.most, 45.0)
            stood += new < 1 <= v
            v = new
            cm += v * DT
        self.assertEqual(stood, 1)
        self.assertGreater(cm, 150)

    def test_tc_sgn_45_red_box(self):
        """TC-SGN-45: a red box with a white label is no STOP sign with a hand: a sign has no red corners."""
        for ahead in (17, 22, 28, 35):
            for wide in (3.0, 6.0):
                rng = np.random.default_rng(ahead)
                img = test_signs.film(test_signs.EYE.put(test_signs.room(rng), (0.0, 0.0, 0.0), [plate(red_box(), wide, wide, ahead + 3.0, 10.0, 0.5)])[0], rng)
                self.assertEqual(test_signs.READER.read(img), [], "%d cm, %.0f cm wide" % (ahead, wide))


if __name__ == "__main__":
    unittest.main()