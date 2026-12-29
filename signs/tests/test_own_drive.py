"""How the car keeps count of its own drive before a sign, how big it thinks that the sign is, and where it stands then. Calculated, without the real car.
Run: python -m unittest discover -s signs/tests"""
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(q) for q in (HERE, HERE.parent) if str(q) not in sys.path]
import rules  # noqa: E402
from test_driver import OnTheRoad, sign_driver  # noqa: E402


class OwnDrive(unittest.TestCase):
    def test_tc_sgn_54_own_drive(self):
        """TC-SGN-54: the car adds up its own drive before a sign from picture to picture, also when the race driver leaves out some of them. A bug found on 29 Dec: those stretches were counted twice, 39 cm instead of 29, and behind a bend every sign was measured too small and too near."""
        D, img = OnTheRoad(), np.full((360, 640, 3), 170, np.uint8)
        for i in range(26):
            D.lane.X[3], D.lane.X[4] = 50.0, 0.02
            D.obey(img, 1.0 + 0.04 * i)
            if i % 3 == 0:
                D.t_seen = 1.0 + 0.04 * i                  # the race driver took only every third picture
        self.assertAlmostEqual(D.pose[2], 1.0, delta=0.02)
        self.assertAlmostEqual(math.hypot(*D.pose[:2]), 2 * 50.0 * math.sin(0.5), delta=0.5)

    def test_tc_sgn_55_size_in_a_bend(self):
        """TC-SGN-55: in a bend the car does not know exactly how far it has turned. Then it says that it does not know yet how big a sign is, or it is nearly right. Never half as big and certain."""
        for wrong in (1.0, 1.15, 0.85, 1.3):               # it believes that it turned so many times as far
            card, x, y, way, own = sign_driver.Card(60.0, 30.0), 0.0, 0.0, 0.0, 0.0
            there, bad = np.array([45.0, 45.0]), 0
            for i in range(34):
                turn = 0.05 if i < 22 else 0.0
                x, y, way, own = x + 1.6 * math.cos(way + turn / 2), y + 1.6 * math.sin(way + turn / 2), way + turn, own + turn * wrong
                pose = (pose[0] + 1.6 * math.cos(own - turn * wrong / 2), pose[1] + 1.6 * math.sin(own - turn * wrong / 2), own) if i else (1.6, 0.0, own)
                dx, dy = there - (x + 3 * math.cos(way), y + 3 * math.sin(way))
                a, b = math.cos(way) * dx + math.sin(way) * dy, math.cos(way) * dy - math.sin(way) * dx
                far = math.hypot(a, b)
                card.look(SimpleNamespace(ahead=1.5 * a, left=1.5 * b, card=6.0, name="no_entry", up=8.0, box=(0, 0, 1160 / far, 1160 / far)), 0.04 * i, pose)
                bad += card.size is not None and not 0.85 * 4 < card.size < 1.15 * 4
            self.assertEqual(bad, 0, wrong)
            self.assertAlmostEqual(card.size, 4.0, delta=0.4)

    def test_tc_sgn_56_stands_too_early(self):
        """TC-SGN-56: the first looks said that the sign is 25 cm nearer than it is, and the car stands. Then it goes on to the right place. A mistake of a few cm does not make it creep."""
        for error, name in ((25.0, "no_entry"), (25.0, "stop"), (3.0, "no_entry")):
            R, t, cm, v, stood = rules.Rules(), 0.0, 0.0, 45.0, []
            while t < 9.0:
                along = 90.0 - cm
                R.see(t, cm, v, [(name, along - (error if t < 1.9 else 0.0), 1, rules.STAND)] if along > 6 else [])
                want = 45.0 if R.most is None else min(R.most, 45.0)
                for _ in range(4):
                    v += min(max(want - v, -1.6), 1.1)
                    cm += max(v, 0.0) * 0.01
                if v < 1.0 and (not stood or cm - stood[-1] > 2.0):
                    stood.append(cm)
                t += 0.04
            places = [90.0 - rules.STAND - q for q in stood]
            if error > 20:
                self.assertEqual(len(stood), 2, (name, places))
                self.assertGreater(places[0], 15.0)
            self.assertLess(abs(places[-1]), 5.0, (name, places))
            self.assertEqual(cm > 90.0, name == "stop")

    def test_tc_sgn_60_one_sign_after_a_quick_turn(self):
        """TC-SGN-60: in a quick turn the car thinks for a moment that it has turned less than it did, and the sign is not where it should be. It is still the same one, so nothing is obeyed twice. Two of a kind in one picture are two."""
        def seen(way, far=40.0, name="stop"):
            return SimpleNamespace(ahead=far * math.cos(way), left=far * math.sin(way), card=6.0, name=name, up=8.0, box=(300, 100, 1700 / far, 1700 / far))
        for way, name, alone, same in ((0.1, "stop", True, True), (0.45, "stop", True, True), (0.45, "stop", False, False), (0.45, "no_entry", True, False), (1.1, "stop", True, False)):
            D = OnTheRoad()
            first = D.remember(seen(0.0), 1.0)
            first.size = 4.0
            again = D.remember(seen(way, 34.0, name), 1.2, alone)
            self.assertEqual(again is first, same, (way, name, alone))
            self.assertEqual(len(D.cards), 2 - same)
            if same and way > 0.2:
                self.assertEqual((len(again.looks), again.before), (1, 4.0))

    def test_tc_sgn_58_as_big_as_the_last_one(self):
        """TC-SGN-58: a sign is most likely as big as the last one of its kind. So the car knows its size after a few looks, also when it hardly moves. Is it another one, twice or half as big, then the looks win. A new road: all is forgotten."""
        def drive_on(D, size, upto):                       # past a sign of this size (cm) that stands 10 cm beside a straight road. What the car believes, from look to look
            out, card = [], None
            for x in np.arange(0.0, upto, 1.6):
                far = math.hypot(55.0 - x, 10.0)
                seen = SimpleNamespace(ahead=(55.0 - x) * 6 / size, left=60 / size, card=6.0, name="no_entry", up=8.0, box=(300, 100, 290 * size / far, 290 * size / far))
                D.pose = (float(x), 0.0, 0.0)
                card = D.remember(seen, float(x))
                out.append(card.size)
            D.cards = []
            return out
        D = OnTheRoad()
        first = drive_on(D, 4.0, 40.0)
        self.assertAlmostEqual(first[-1], 4.0, delta=0.2)
        again = drive_on(D, 4.0, 40.0)
        self.assertLess(sum(q is None for q in again), sum(q is None for q in first))
        for size in (8.0, 2.0):
            other = drive_on(D, size, 44.0)
            self.assertAlmostEqual(other[-1], size, delta=0.08 * size)
            drive_on(D, 4.0, 44.0)
        D.forget(road=True)
        self.assertEqual(D.sizes, {})


if __name__ == "__main__":
    unittest.main()
